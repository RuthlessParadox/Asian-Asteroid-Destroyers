from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["TSKInferenceEngine"]

_EPSILON: Final[float] = 1e-10


class _ScalarClause(NamedTuple):
    input_index: int
    lower: float
    upper: float
    inverse_left: float
    inverse_right: float


class _CompiledScalarRule(NamedTuple):
    mask_value: float
    clauses: tuple[_ScalarClause, ...]
    coefficients: tuple[float, ...]
    offset: float


class _BatchClauseGroup(NamedTuple):
    input_index: int
    lower: float
    upper: float
    inverse_left: float
    inverse_right: float
    single_rule_index: int
    rule_indices: npt.NDArray[np.intp] | None


class _RuleMaskApplication(NamedTuple):
    rule_index: int
    mask_value: float


def _consequent_dot(
    offset: float,
    coefficients: tuple[float, ...],
    inputs: Sequence[float],
) -> float:
    coefficient_count = len(coefficients)
    if coefficient_count == 4:
        return (
            offset
            + coefficients[0] * inputs[0]
            + coefficients[1] * inputs[1]
            + coefficients[2] * inputs[2]
            + coefficients[3] * inputs[3]
        )
    if coefficient_count == 5:
        return (
            offset
            + coefficients[0] * inputs[0]
            + coefficients[1] * inputs[1]
            + coefficients[2] * inputs[2]
            + coefficients[3] * inputs[3]
            + coefficients[4] * inputs[4]
        )
    if coefficient_count == 3:
        return (
            offset
            + coefficients[0] * inputs[0]
            + coefficients[1] * inputs[1]
            + coefficients[2] * inputs[2]
        )
    if coefficient_count == 2:
        return (
            offset + coefficients[0] * inputs[0] + coefficients[1] * inputs[1]
        )
    if coefficient_count == 1:
        return offset + coefficients[0] * inputs[0]
    if coefficient_count == 0:
        return offset

    total = offset
    for index in range(coefficient_count):
        total += coefficients[index] * inputs[index]
    return total


class TSKInferenceEngine:
    __slots__: tuple[str, ...] = (
        "_rules_count",
        "_inputs_count",
        "_antecedent_map",
        "_antecedent_active",
        "_membership_function_types",
        "_membership_function_params",
        "_coefficients",
        "_offsets",
        "_activation_masks",
        "_scalar_rules",
        "_active_rules_count",
        "_batch_clause_groups",
        "_rule_mask_applications",
        "_active_coefficient_matrix",
        "_active_offsets",
        "_scratch_clause",
        "_scratch_rise",
        "_scratch_fall",
        "_scratch_out",
        "_firing_scratch",
        "_consequent_scratch",
    )

    _rules_count: Final[int]
    _inputs_count: Final[int]

    _antecedent_map: Final[npt.NDArray[np.intp]]
    _antecedent_active: Final[npt.NDArray[np.bool]]
    _membership_function_types: Final[npt.NDArray[np.int8]]
    _membership_function_params: Final[npt.NDArray[np.float64]]

    _coefficients: Final[npt.NDArray[np.float64]]
    _offsets: Final[npt.NDArray[np.float64]]
    _activation_masks: Final[npt.NDArray[np.float64]]

    _scalar_rules: Final[tuple[_CompiledScalarRule, ...]]
    _active_rules_count: Final[int]
    _batch_clause_groups: Final[tuple[_BatchClauseGroup, ...]]
    _rule_mask_applications: Final[tuple[_RuleMaskApplication, ...]]
    _active_coefficient_matrix: Final[npt.NDArray[np.float64]]
    _active_offsets: Final[npt.NDArray[np.float64]]

    _scratch_clause: npt.NDArray[np.float64]
    _scratch_rise: npt.NDArray[np.float64]
    _scratch_fall: npt.NDArray[np.float64]
    _scratch_out: npt.NDArray[np.float64]
    _firing_scratch: npt.NDArray[np.float64]
    _consequent_scratch: npt.NDArray[np.float64]

    def __init__(
        self,
        rules_count: int,
        inputs_count: int,
        antecedent_map: npt.NDArray[np.intp],
        membership_function_types: npt.NDArray[np.int8],
        membership_function_params: npt.NDArray[np.float64],
        coefficients: npt.NDArray[np.float64],
        offsets: npt.NDArray[np.float64],
        activation_masks: npt.NDArray[np.float64],
        antecedent_active: npt.NDArray[np.bool] | None = None,
    ) -> None:
        self._rules_count = rules_count
        self._inputs_count = inputs_count

        self._antecedent_map = antecedent_map
        if antecedent_active is None:
            self._antecedent_active = np.ones(
                (rules_count, inputs_count),
                dtype=bool,
            )
        else:
            self._antecedent_active = antecedent_active

        self._membership_function_types = membership_function_types
        self._membership_function_params = membership_function_params

        self._coefficients = coefficients
        self._offsets = offsets
        self._activation_masks = activation_masks

        (
            scalar_rules,
            self._batch_clause_groups,
            self._rule_mask_applications,
            self._active_coefficient_matrix,
            self._active_offsets,
        ) = self._compile_rules()
        self._scalar_rules = scalar_rules
        self._active_rules_count = len(scalar_rules)

        self._scratch_clause = np.empty(0, dtype=np.float64)
        self._scratch_rise = np.empty(0, dtype=np.float64)
        self._scratch_fall = np.empty(0, dtype=np.float64)
        self._scratch_out = np.empty(0, dtype=np.float64)
        self._firing_scratch = np.empty((0, 0), dtype=np.float64)
        self._consequent_scratch = np.empty((0, 0), dtype=np.float64)

    @property
    def rules_count(self) -> int:
        return self._rules_count

    @property
    def inputs_count(self) -> int:
        return self._inputs_count

    def infer(
        self,
        inputs: Sequence[float],
        fallback_default: float = 0.0,
    ) -> float:
        """Evaluates a single input vector of length `inputs_count`."""
        input_count = self._inputs_count
        actual_count = len(inputs)
        if actual_count != input_count:
            raise ValueError(
                f"Expected input sequence of length {input_count}, "
                + f"got length {actual_count}."
            )

        scalar_rules = self._scalar_rules
        if not scalar_rules:
            return fallback_default

        weighted_sum = 0.0
        total_weight = 0.0

        for (
            mask_value,
            clauses,
            coefficients,
            offset,
        ) in scalar_rules:
            firing = 1.0
            for (
                input_index,
                lower,
                upper,
                inverse_left,
                inverse_right,
            ) in clauses:
                x = inputs[input_index]
                if x <= lower or x >= upper:
                    firing = 0.0
                    break
                rise = (x - lower) * inverse_left
                fall = (upper - x) * inverse_right
                membership = rise if rise < fall else fall
                if membership <= 0.0:
                    firing = 0.0
                    break
                if membership < 1.0:
                    firing *= membership

            if firing == 0.0:
                continue

            strength = firing * mask_value
            consequent = _consequent_dot(offset, coefficients, inputs)
            weighted_sum += strength * consequent
            total_weight += strength

        if total_weight == 0.0:
            return fallback_default

        return weighted_sum / total_weight

    def infer_batch(
        self,
        inputs_batch: npt.NDArray[np.float64],
        fallback_default: float = 0.0,
    ) -> npt.NDArray[np.float64]:
        """Evaluates a 2D batch of inputs with shape `(batch_size, inputs_count)`.

        Returns a 1D array of shape `(batch_size,)`.
        """
        batch_array = np.asarray(inputs_batch, dtype=np.float64)
        if batch_array.ndim != 2 or batch_array.shape[1] != self._inputs_count:
            raise ValueError(
                "Expected 2D input batch with shape "
                + f"(N, {self._inputs_count}), got shape {batch_array.shape}."
            )

        batch_size = batch_array.shape[0]
        if batch_size == 0 or self._active_rules_count == 0:
            return np.full(batch_size, fallback_default, dtype=np.float64)

        return self._infer_batch_unchecked(
            batch_array=batch_array,
            batch_size=batch_size,
            fallback_default=fallback_default,
        )

    @override
    def __repr__(self) -> str:
        return (
            f"TSKInferenceEngine(rules_count={self._rules_count}, "
            + f"inputs_count={self._inputs_count})"
        )

    def _compile_rules(
        self,
    ) -> tuple[
        tuple[_CompiledScalarRule, ...],
        tuple[_BatchClauseGroup, ...],
        tuple[_RuleMaskApplication, ...],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        scalar_rules: list[_CompiledScalarRule] = []
        clause_to_rules: dict[
            tuple[int, float, float, float, float],
            list[int],
        ] = {}
        mask_applications: list[_RuleMaskApplication] = []
        active_coefficient_rows: list[list[float]] = []
        active_offsets_list: list[float] = []

        membership_function_types: list[int] = (  # pyright: ignore[reportAny]
            self._membership_function_types.tolist()
        )
        membership_function_params: list[  # pyright: ignore[reportAny]
            list[float]
        ] = self._membership_function_params.tolist()
        antecedent_map_rows: list[list[int]] = (  # pyright: ignore[reportAny]
            self._antecedent_map.tolist()
        )
        antecedent_active_rows: list[  # pyright: ignore[reportAny]
            list[bool]
        ] = self._antecedent_active.tolist()
        coefficient_rows: list[list[float]] = (  # pyright: ignore[reportAny]
            self._coefficients.tolist()
        )
        offsets_list: list[float] = (  # pyright: ignore[reportAny]
            self._offsets.tolist()
        )
        masks_list: list[float] = (  # pyright: ignore[reportAny]
            self._activation_masks.tolist()
        )

        active_rule_index = 0
        for rule_index in range(self._rules_count):
            mask_value = masks_list[rule_index]
            if mask_value == 0.0:
                continue

            clauses: list[_ScalarClause] = []
            rule_map = antecedent_map_rows[rule_index]
            rule_active = antecedent_active_rows[rule_index]

            for input_index in range(self._inputs_count):
                if not rule_active[input_index]:
                    continue
                membership_function_index = rule_map[input_index]
                membership_function_type = membership_function_types[
                    membership_function_index
                ]
                param = membership_function_params[membership_function_index]

                if membership_function_type == 0:
                    lower = param[0]
                    center = param[1]
                    upper = param[2]
                    inverse_left = 1.0 / max(center - lower, _EPSILON)
                    inverse_right = 1.0 / max(upper - center, _EPSILON)
                elif membership_function_type == 1:
                    lower = param[0]
                    left_peak = param[1]
                    right_peak = param[2]
                    upper = param[3]
                    inverse_left = 1.0 / max(left_peak - lower, _EPSILON)
                    inverse_right = 1.0 / max(upper - right_peak, _EPSILON)
                else:
                    raise ValueError("unknown membership function type")

                clause_key = (
                    input_index,
                    lower,
                    upper,
                    inverse_left,
                    inverse_right,
                )
                clauses.append(
                    _ScalarClause(
                        input_index=input_index,
                        lower=lower,
                        upper=upper,
                        inverse_left=inverse_left,
                        inverse_right=inverse_right,
                    )
                )
                clause_to_rules.setdefault(clause_key, []).append(
                    active_rule_index
                )

            rule_coefficients = coefficient_rows[rule_index]
            rule_offset = offsets_list[rule_index]

            scalar_rules.append(
                _CompiledScalarRule(
                    mask_value=mask_value,
                    clauses=tuple(clauses),
                    coefficients=tuple(rule_coefficients),
                    offset=rule_offset,
                )
            )
            if mask_value != 1.0:
                mask_applications.append(
                    _RuleMaskApplication(
                        rule_index=active_rule_index,
                        mask_value=mask_value,
                    )
                )

            active_coefficient_rows.append(rule_coefficients)
            active_offsets_list.append(rule_offset)
            active_rule_index += 1

        batch_clause_groups: list[_BatchClauseGroup] = []
        for key, rule_indices in clause_to_rules.items():
            if len(rule_indices) == 1:
                batch_clause_groups.append(
                    _BatchClauseGroup(
                        input_index=key[0],
                        lower=key[1],
                        upper=key[2],
                        inverse_left=key[3],
                        inverse_right=key[4],
                        single_rule_index=rule_indices[0],
                        rule_indices=None,
                    )
                )
            else:
                batch_clause_groups.append(
                    _BatchClauseGroup(
                        input_index=key[0],
                        lower=key[1],
                        upper=key[2],
                        inverse_left=key[3],
                        inverse_right=key[4],
                        single_rule_index=-1,
                        rule_indices=np.asarray(rule_indices, dtype=np.intp),
                    )
                )

        if active_coefficient_rows:
            active_coefficient_matrix = np.ascontiguousarray(
                np.asarray(active_coefficient_rows, dtype=np.float64).T
            )
            active_offsets = np.asarray(active_offsets_list, dtype=np.float64)
        else:
            active_coefficient_matrix = np.empty(
                (self._inputs_count, 0),
                dtype=np.float64,
            )
            active_offsets = np.empty(0, dtype=np.float64)

        return (
            tuple(scalar_rules),
            tuple(batch_clause_groups),
            tuple(mask_applications),
            active_coefficient_matrix,
            active_offsets,
        )

    def _infer_batch_unchecked(
        self,
        batch_array: npt.NDArray[np.float64],
        batch_size: int,
        fallback_default: float = 0.0,
    ) -> npt.NDArray[np.float64]:
        active_rule_count = self._active_rules_count
        if batch_size == 0 or active_rule_count == 0:
            return np.full(batch_size, fallback_default, dtype=np.float64)

        firing_matrix = self._get_firing_scratch(batch_size, active_rule_count)
        firing_matrix.fill(1.0)

        clause_buffer = self._get_scratch_clause(batch_size)
        rise_buffer = self._get_scratch_rise(batch_size)
        fall_buffer = self._get_scratch_fall(batch_size)

        subtract = np.subtract
        minimum = np.minimum
        maximum = np.maximum

        for (
            input_index,
            lower,
            upper,
            inverse_left,
            inverse_right,
            single_rule_index,
            rule_indices,
        ) in self._batch_clause_groups:
            x_column = batch_array[:, input_index]
            _ = subtract(x_column, lower, out=rise_buffer)
            rise_buffer *= inverse_left
            _ = subtract(upper, x_column, out=fall_buffer)
            fall_buffer *= inverse_right
            _ = minimum(rise_buffer, fall_buffer, out=clause_buffer)
            _ = maximum(clause_buffer, 0.0, out=clause_buffer)
            _ = minimum(clause_buffer, 1.0, out=clause_buffer)

            if rule_indices is None:
                firing_matrix[:, single_rule_index] *= clause_buffer
            else:
                firing_matrix[:, rule_indices] *= clause_buffer[:, None]

        if self._rule_mask_applications:
            for rule_index, mask_value in self._rule_mask_applications:
                firing_matrix[:, rule_index] *= mask_value

        total_weights: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(firing_matrix, axis=1)
        active_mask: npt.NDArray[np.bool] = (  # pyright: ignore[reportAny]
            total_weights != 0.0
        )
        if not np.any(active_mask):
            return np.full(batch_size, fallback_default, dtype=np.float64)

        consequents = self._get_consequent_scratch(
            batch_size,
            active_rule_count,
        )
        _ = np.matmul(
            batch_array,
            self._active_coefficient_matrix,
            out=consequents,
        )
        consequents += self._active_offsets
        consequents *= firing_matrix

        weighted_sums: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(consequents, axis=1)

        out = self._get_scratch_out(batch_size)
        out.fill(fallback_default)
        _ = np.divide(
            weighted_sums,
            total_weights,
            out=out,
            where=active_mask,
        )
        return out

    def _get_scratch_clause(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_clause.shape[0] < size:
            self._scratch_clause = np.empty(size, dtype=np.float64)
        return self._scratch_clause[:size]

    def _get_scratch_rise(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_rise.shape[0] < size:
            self._scratch_rise = np.empty(size, dtype=np.float64)
        return self._scratch_rise[:size]

    def _get_scratch_fall(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_fall.shape[0] < size:
            self._scratch_fall = np.empty(size, dtype=np.float64)
        return self._scratch_fall[:size]

    def _get_scratch_out(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_out.shape[0] < size:
            self._scratch_out = np.empty(size, dtype=np.float64)
        return self._scratch_out[:size]

    def _get_firing_scratch(
        self,
        batch_size: int,
        active_rules_count: int,
    ) -> npt.NDArray[np.float64]:
        rows, columns = self._firing_scratch.shape
        if rows < batch_size or columns < active_rules_count:
            self._firing_scratch = np.empty(
                (max(rows, batch_size), max(columns, active_rules_count)),
                dtype=np.float64,
            )
        return self._firing_scratch[:batch_size, :active_rules_count]

    def _get_consequent_scratch(
        self,
        batch_size: int,
        active_rules_count: int,
    ) -> npt.NDArray[np.float64]:
        rows, columns = self._consequent_scratch.shape
        if rows < batch_size or columns < active_rules_count:
            self._consequent_scratch = np.empty(
                (max(rows, batch_size), max(columns, active_rules_count)),
                dtype=np.float64,
            )
        return self._consequent_scratch[:batch_size, :active_rules_count]
