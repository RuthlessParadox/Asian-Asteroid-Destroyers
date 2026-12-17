from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["TSKInferenceEngine"]

_EPSILON: Final[float] = 1e-10


class _TriangularClause(NamedTuple):
    input_index: int
    left: float
    center: float
    right: float
    inverse_left: float
    inverse_right: float


class _TrapezoidalClause(NamedTuple):
    input_index: int
    left_base: float
    left_peak: float
    right_peak: float
    right_base: float
    inverse_left: float
    inverse_right: float


class _CompiledAntecedents(NamedTuple):
    mask_value: float
    triangular_clauses: tuple[_TriangularClause, ...]
    trapezoidal_clauses: tuple[_TrapezoidalClause, ...]


class _CompiledRule(NamedTuple):
    antecedents: _CompiledAntecedents
    coefficients: tuple[float, ...]
    offset: float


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
        "_compiled_rules",
        "_active_coefficient_matrix",
        "_active_offsets",
        "_scratch_1d",
        "_scratch_rise",
        "_scratch_fall",
        "_firing_scratch",
        "_consequent_scratch",
        "_weighted_scratch",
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

    _compiled_rules: Final[tuple[_CompiledRule, ...]]
    _active_coefficient_matrix: Final[npt.NDArray[np.float64]]
    _active_offsets: Final[npt.NDArray[np.float64]]

    _scratch_1d: npt.NDArray[np.float64]
    _scratch_rise: npt.NDArray[np.float64]
    _scratch_fall: npt.NDArray[np.float64]
    _firing_scratch: npt.NDArray[np.float64]
    _consequent_scratch: npt.NDArray[np.float64]
    _weighted_scratch: npt.NDArray[np.float64]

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
            self._compiled_rules,
            self._active_coefficient_matrix,
            self._active_offsets,
        ) = self._compile_rules()

        self._scratch_1d = np.empty(0, dtype=np.float64)
        self._scratch_rise = np.empty(0, dtype=np.float64)
        self._scratch_fall = np.empty(0, dtype=np.float64)
        self._firing_scratch = np.empty((0, 0), dtype=np.float64)
        self._consequent_scratch = np.empty((0, 0), dtype=np.float64)
        self._weighted_scratch = np.empty((0, 0), dtype=np.float64)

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
        if self._rules_count == 0 or not self._compiled_rules:
            return fallback_default

        weighted_sum = 0.0
        total_weight = 0.0

        for rule in self._compiled_rules:
            antecedents = rule.antecedents
            firing = 1.0

            for (
                input_index,
                left,
                _center,
                right,
                inverse_left,
                inverse_right,
            ) in antecedents.triangular_clauses:
                x = inputs[input_index]
                if x <= left or x >= right:
                    firing = 0.0
                    break
                rise = (x - left) * inverse_left
                fall = (right - x) * inverse_right
                membership = rise if rise < fall else fall
                if membership <= 0.0:
                    firing = 0.0
                    break
                if membership < 1.0:
                    firing *= membership

            if firing == 0.0:
                continue

            for (
                input_index,
                left_base,
                _left_peak,
                _right_peak,
                right_base,
                inverse_left,
                inverse_right,
            ) in antecedents.trapezoidal_clauses:
                x = inputs[input_index]
                if x <= left_base or x >= right_base:
                    firing = 0.0
                    break
                rise = (x - left_base) * inverse_left
                fall = (right_base - x) * inverse_right
                tent = rise if rise < fall else fall
                membership = tent if tent < 1.0 else 1.0
                if membership <= 0.0:
                    firing = 0.0
                    break
                if membership < 1.0:
                    firing *= membership

            if firing == 0.0:
                continue

            strength = firing * antecedents.mask_value
            consequent = rule.offset
            coefficients = rule.coefficients
            for index in range(input_count):
                consequent += coefficients[index] * inputs[index]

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
        if (
            batch_size == 0
            or self._rules_count == 0
            or not self._compiled_rules
        ):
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
        tuple[_CompiledRule, ...],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        compiled_rules: list[_CompiledRule] = []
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

        for rule_index in range(self._rules_count):
            mask_value = masks_list[rule_index]
            if mask_value == 0.0:
                continue

            triangular_clauses: list[_TriangularClause] = []
            trapezoidal_clauses: list[_TrapezoidalClause] = []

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
                    left = param[0]
                    center = param[1]
                    right = param[2]
                    triangular_clauses.append(
                        _TriangularClause(
                            input_index=input_index,
                            left=left,
                            center=center,
                            right=right,
                            inverse_left=(1.0 / max(center - left, _EPSILON)),
                            inverse_right=(
                                1.0 / max(right - center, _EPSILON)
                            ),
                        )
                    )
                elif membership_function_type == 1:
                    left_base = param[0]
                    left_peak = param[1]
                    right_peak = param[2]
                    right_base = param[3]
                    trapezoidal_clauses.append(
                        _TrapezoidalClause(
                            input_index=input_index,
                            left_base=left_base,
                            left_peak=left_peak,
                            right_peak=right_peak,
                            right_base=right_base,
                            inverse_left=(
                                1.0 / max(left_peak - left_base, _EPSILON)
                            ),
                            inverse_right=(
                                1.0 / max(right_base - right_peak, _EPSILON)
                            ),
                        )
                    )
                else:
                    raise ValueError("unknown membership function type")

            rule_coefficients = coefficient_rows[rule_index]
            rule_offset = offsets_list[rule_index]

            compiled_rules.append(
                _CompiledRule(
                    antecedents=_CompiledAntecedents(
                        mask_value=mask_value,
                        triangular_clauses=tuple(triangular_clauses),
                        trapezoidal_clauses=tuple(trapezoidal_clauses),
                    ),
                    coefficients=tuple(rule_coefficients),
                    offset=rule_offset,
                )
            )
            active_coefficient_rows.append(rule_coefficients)
            active_offsets_list.append(rule_offset)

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

        return tuple(compiled_rules), active_coefficient_matrix, active_offsets

    def _infer_batch_unchecked(
        self,
        batch_array: npt.NDArray[np.float64],
        batch_size: int,
        fallback_default: float = 0.0,
    ) -> npt.NDArray[np.float64]:
        active_rules = self._compiled_rules
        active_rule_count = len(active_rules)
        if batch_size == 0 or self._rules_count == 0 or active_rule_count == 0:
            return np.full(batch_size, fallback_default, dtype=np.float64)

        firing_matrix = self._get_firing_scratch(batch_size, active_rule_count)
        firing_matrix.fill(1.0)
        clause_scratch = self._get_scratch_1d(batch_size)
        rise_scratch = self._get_scratch_rise(batch_size)
        fall_scratch = self._get_scratch_fall(batch_size)

        for rule_index, rule in enumerate(active_rules):
            antecedents = rule.antecedents
            destination = firing_matrix[:, rule_index]
            initialized = False

            for (
                input_index,
                left,
                _center,
                right,
                inverse_left,
                inverse_right,
            ) in antecedents.triangular_clauses:
                x_column = batch_array[:, input_index]
                if not initialized:
                    self._evaluate_triangular_into_output(
                        x_column,
                        left,
                        right,
                        inverse_left,
                        inverse_right,
                        destination,
                        rise_scratch,
                        fall_scratch,
                    )
                    initialized = True
                else:
                    self._evaluate_triangular_into_output(
                        x_column,
                        left,
                        right,
                        inverse_left,
                        inverse_right,
                        clause_scratch,
                        rise_scratch,
                        fall_scratch,
                    )
                    destination *= clause_scratch

            for (
                input_index,
                left_base,
                _left_peak,
                _right_peak,
                right_base,
                inverse_left,
                inverse_right,
            ) in antecedents.trapezoidal_clauses:
                x_column = batch_array[:, input_index]
                if not initialized:
                    self._evaluate_trapezoidal_into_output(
                        x_column,
                        left_base,
                        right_base,
                        inverse_left,
                        inverse_right,
                        destination,
                        rise_scratch,
                        fall_scratch,
                    )
                    initialized = True
                else:
                    self._evaluate_trapezoidal_into_output(
                        x_column,
                        left_base,
                        right_base,
                        inverse_left,
                        inverse_right,
                        clause_scratch,
                        rise_scratch,
                        fall_scratch,
                    )
                    destination *= clause_scratch

            mask_value = antecedents.mask_value
            if mask_value != 1.0:
                destination *= mask_value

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

        weighted_buffer = self._get_weighted_scratch(
            batch_size,
            active_rule_count,
        )
        _ = np.multiply(firing_matrix, consequents, out=weighted_buffer)
        weighted_sums: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(weighted_buffer, axis=1)
        safe_weights = np.where(active_mask, total_weights, 1.0)
        return np.where(
            active_mask,
            weighted_sums / safe_weights,
            fallback_default,
        )

    def _get_scratch_1d(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_1d.shape[0] < size:
            self._scratch_1d = np.empty(size, dtype=np.float64)
        return self._scratch_1d[:size]

    def _get_scratch_rise(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_rise.shape[0] < size:
            self._scratch_rise = np.empty(size, dtype=np.float64)
        return self._scratch_rise[:size]

    def _get_scratch_fall(self, size: int) -> npt.NDArray[np.float64]:
        if self._scratch_fall.shape[0] < size:
            self._scratch_fall = np.empty(size, dtype=np.float64)
        return self._scratch_fall[:size]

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

    def _get_weighted_scratch(
        self,
        batch_size: int,
        active_rules_count: int,
    ) -> npt.NDArray[np.float64]:
        rows, columns = self._weighted_scratch.shape
        if rows < batch_size or columns < active_rules_count:
            self._weighted_scratch = np.empty(
                (max(rows, batch_size), max(columns, active_rules_count)),
                dtype=np.float64,
            )
        return self._weighted_scratch[:batch_size, :active_rules_count]

    @staticmethod
    def _evaluate_triangular_into_output(
        x_column: npt.NDArray[np.float64],
        left: float,
        right: float,
        inverse_left: float,
        inverse_right: float,
        output: npt.NDArray[np.float64],
        rise_buffer: npt.NDArray[np.float64],
        fall_buffer: npt.NDArray[np.float64],
    ) -> None:
        _ = np.subtract(x_column, left, out=rise_buffer)
        rise_buffer *= inverse_left
        _ = np.subtract(right, x_column, out=fall_buffer)
        fall_buffer *= inverse_right
        _ = np.minimum(rise_buffer, fall_buffer, out=output)
        _ = np.clip(output, 0.0, 1.0, out=output)

    @staticmethod
    def _evaluate_trapezoidal_into_output(
        x_column: npt.NDArray[np.float64],
        left_base: float,
        right_base: float,
        inverse_left: float,
        inverse_right: float,
        output: npt.NDArray[np.float64],
        rise_buffer: npt.NDArray[np.float64],
        fall_buffer: npt.NDArray[np.float64],
    ) -> None:
        _ = np.subtract(x_column, left_base, out=rise_buffer)
        rise_buffer *= inverse_left
        _ = np.subtract(right_base, x_column, out=fall_buffer)
        fall_buffer *= inverse_right
        _ = np.minimum(rise_buffer, fall_buffer, out=output)
        _ = np.clip(output, 0.0, 1.0, out=output)
