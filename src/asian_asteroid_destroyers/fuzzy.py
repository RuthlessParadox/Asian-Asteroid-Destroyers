from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["RuleEvaluationResult", "TSKInferenceEngine"]

_EPSILON: Final[float] = 1e-10

_IsActive = bool
_ActiveMask = float
_MembershipFunctionType = int
_InputIndex = int
_Parameter = float
_InverseLeftSpan = float
_InverseRightSpan = float
_TriangularClause = tuple[
    _MembershipFunctionType,
    _InputIndex,
    _Parameter,
    _Parameter,
    _Parameter,
    _InverseLeftSpan,
    _InverseRightSpan,
]
_TrapezoidalClause = tuple[
    _MembershipFunctionType,
    _InputIndex,
    _Parameter,
    _Parameter,
    _Parameter,
    _Parameter,
    _InverseLeftSpan,
    _InverseRightSpan,
]
_ScalarClause = _TriangularClause | _TrapezoidalClause
_Coefficient = float
_Offset = float
_CompiledScalarRule = tuple[
    _IsActive,
    _ActiveMask,
    tuple[_ScalarClause, ...],
    tuple[_Coefficient, ...],
    _Offset,
]


class RuleEvaluationResult(NamedTuple):
    firing_strength: float
    consequent_value: float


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

    # Pre-extracted tuples for fast single-vector inference:
    # (is_active, active_mask_float, clauses, coefficients_tuple, offset_float)
    # where each clause is triangular:
    # (0, input_index, left, center, right,
    # inverse_left_span, inverse_right_span)
    # or trapezoidal:
    # (1, input_index, left_base, left_peak, right_peak, right_base,
    # inverse_left_span, inverse_right_span)
    _scalar_rules: Final[
        tuple[
            tuple[
                bool,
                float,
                tuple[
                    tuple[int, int, float, float, float, float, float]
                    | tuple[
                        int, int, float, float, float, float, float, float
                    ],
                    ...,
                ],
                tuple[float, ...],
                float,
            ],
            ...,
        ]
    ]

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

        self._scalar_rules = self._build_scalar_rules()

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
        if len(inputs) != input_count:
            raise ValueError(
                f"Expected input sequence of length {input_count}, "
                + f"got length {len(inputs)}."
            )
        if self._rules_count == 0:
            return fallback_default

        weighted_sum = 0.0
        total_weight = 0.0

        for (
            is_active,
            mask_value,
            clauses,
            coefficients,
            offset,
        ) in self._scalar_rules:
            if not is_active:
                continue

            firing = 1.0
            for clause in clauses:
                if clause[0] == 0:
                    (
                        _,
                        input_index,
                        left,
                        center,
                        right,
                        inverse_left,
                        inverse_right,
                    ) = clause
                    x = inputs[input_index]
                    if x <= left or x >= right:
                        mu = 0.0
                    elif x < center:
                        mu = (x - left) * inverse_left
                    else:
                        mu = (right - x) * inverse_right
                elif clause[0] == 1:
                    (
                        _,
                        input_index,
                        left_base,
                        left_peak,
                        right_peak,
                        right_base,
                        inverse_left,
                        inverse_right,
                    ) = clause
                    x = inputs[input_index]
                    if x <= left_base or x >= right_base:
                        mu = 0.0
                    elif left_peak <= x <= right_peak:
                        mu = 1.0
                    elif x < left_peak:
                        mu = (x - left_base) * inverse_left
                    else:
                        mu = (right_base - x) * inverse_right
                else:
                    raise ValueError("unknown membership function type")

                firing *= mu
                if firing == 0.0:
                    break

            if firing == 0.0:
                continue

            strength = firing * mask_value
            consequent = offset
            for i in range(input_count):
                consequent += coefficients[i] * inputs[i]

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
                f"Expected 2D input batch with shape (N, {self._inputs_count}), "
                + f"got shape {batch_array.shape}."
            )

        batch_size = batch_array.shape[0]
        if batch_size == 0 or self._rules_count == 0:
            return np.full(batch_size, fallback_default, dtype=np.float64)

        # params: (R, I, 4), types: (R, I)
        params = self._membership_function_params[self._antecedent_map]
        types = self._membership_function_types[self._antecedent_map]

        # x: (B, 1, I) broadcasts against (1, R, I)
        x = batch_array[:, np.newaxis, :]

        triangular_left = params[np.newaxis, :, :, 0]
        triangular_center = params[np.newaxis, :, :, 1]
        triangular_right = params[np.newaxis, :, :, 2]

        triangular_inverse_left = 1.0 / np.maximum(
            triangular_center - triangular_left,
            _EPSILON,
        )
        triangular_inverse_right = 1.0 / np.maximum(
            triangular_right - triangular_center,
            _EPSILON,
        )

        triangular_mu = np.where(
            (x <= triangular_left) | (x >= triangular_right),
            0.0,
            np.where(
                x < triangular_center,
                (x - triangular_left) * triangular_inverse_left,
                (triangular_right - x) * triangular_inverse_right,
            ),
        )

        trapezoidal_left_base = params[np.newaxis, :, :, 0]
        trapezoidal_left_peak = params[np.newaxis, :, :, 1]
        trapezoidal_right_peak = params[np.newaxis, :, :, 2]
        trapezoidal_right_base = params[np.newaxis, :, :, 3]

        trapezoidal_inverse_left = 1.0 / np.maximum(
            trapezoidal_left_peak - trapezoidal_left_base,
            _EPSILON,
        )
        trapezoidal_inverse_right = 1.0 / np.maximum(
            trapezoidal_right_base - trapezoidal_right_peak,
            _EPSILON,
        )

        trapezoidal_mu = np.where(
            (x <= trapezoidal_left_base) | (x >= trapezoidal_right_base),
            0.0,
            np.where(
                (x >= trapezoidal_left_peak) & (x <= trapezoidal_right_peak),
                1.0,
                np.where(
                    x < trapezoidal_left_peak,
                    (x - trapezoidal_left_base) * trapezoidal_inverse_left,
                    (trapezoidal_right_base - x) * trapezoidal_inverse_right,
                ),
            ),
        )

        is_triangular = types[np.newaxis, :, :] == 0
        clause_mu = np.where(is_triangular, triangular_mu, trapezoidal_mu)
        clause_mu = np.where(
            self._antecedent_active[np.newaxis, :, :],
            clause_mu,
            1.0,
        )

        # Product t-norm across inputs per rule -> (B, R)
        raw_strengths = np.prod(clause_mu, axis=2)
        firing_strengths = (
            raw_strengths * self._activation_masks[np.newaxis, :]
        )

        # First-order TSK linear consequents per rule -> (B, R)
        consequents = (
            batch_array @ self._coefficients.T + self._offsets[np.newaxis, :]
        )

        total_weights = np.sum(firing_strengths, axis=1)  # (B,)
        weighted_sums = np.sum(firing_strengths * consequents, axis=1)  # (B,)

        active_mask = total_weights != 0.0
        safe_weights = np.where(active_mask, total_weights, 1.0)
        return np.where(
            active_mask,
            weighted_sums / safe_weights,
            fallback_default,
        )

    @override
    def __repr__(self) -> str:
        return (
            f"TSKInferenceEngine(rules_count={self._rules_count}, "
            + f"inputs_count={self._inputs_count})"
        )

    def _build_scalar_rules(
        self,
    ) -> tuple[
        tuple[
            bool,
            float,
            tuple[
                tuple[int, int, float, float, float, float, float]
                | tuple[int, int, float, float, float, float, float, float],
                ...,
            ],
            tuple[float, ...],
            float,
        ],
        ...,
    ]:
        compiled: list[
            tuple[
                bool,
                float,
                tuple[
                    tuple[int, int, float, float, float, float, float]
                    | tuple[
                        int, int, float, float, float, float, float, float
                    ],
                    ...,
                ],
                tuple[float, ...],
                float,
            ]
        ] = []

        membership_function_types_list: list[int] = (
            self._membership_function_types.tolist()
        )
        membership_function_params_rows: list[list[float]] = (
            self._membership_function_params.tolist()
        )
        antecedent_map_rows: list[list[int]] = self._antecedent_map.tolist()
        antecedent_active_rows: list[list[bool]] = (
            self._antecedent_active.tolist()
        )
        coefficient_rows: list[tuple[float, ...]] = list(
            map(tuple, self._coefficients.tolist())
        )
        offsets_list: list[float] = self._offsets.tolist()
        masks_list: list[float] = self._activation_masks.tolist()

        for rule in range(self._rules_count):
            mask_value = masks_list[rule]
            is_active = mask_value != 0.0
            clauses: list[
                tuple[int, int, float, float, float, float, float]
                | tuple[int, int, float, float, float, float, float, float]
            ] = []

            if is_active:
                rule_map = antecedent_map_rows[rule]
                rule_active = antecedent_active_rows[rule]
                for input_index in range(self._inputs_count):
                    if not rule_active[input_index]:
                        continue
                    membership_function_index = rule_map[input_index]
                    membership_function_type = membership_function_types_list[
                        membership_function_index
                    ]
                    param = membership_function_params_rows[
                        membership_function_index
                    ]
                    if membership_function_type == 0:
                        left = param[0]
                        center = param[1]
                        right = param[2]
                        inverse_left = 1.0 / max(center - left, _EPSILON)
                        inverse_right = 1.0 / max(right - center, _EPSILON)
                        clauses.append(
                            (
                                0,
                                input_index,
                                left,
                                center,
                                right,
                                inverse_left,
                                inverse_right,
                            )
                        )
                    elif membership_function_type == 1:
                        left_base = param[0]
                        left_peak = param[1]
                        right_peak = param[2]
                        right_base = param[3]
                        inverse_left = 1.0 / max(
                            left_peak - left_base, _EPSILON
                        )
                        inverse_right = 1.0 / max(
                            right_base - right_peak, _EPSILON
                        )
                        clauses.append(
                            (
                                1,
                                input_index,
                                left_base,
                                left_peak,
                                right_peak,
                                right_base,
                                inverse_left,
                                inverse_right,
                            )
                        )
                    else:
                        raise ValueError("unknown membership function type")

            compiled.append(
                (
                    is_active,
                    mask_value,
                    tuple(clauses),
                    coefficient_rows[rule],
                    offsets_list[rule],
                )
            )

        return tuple(compiled)
