from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol

import numpy as np
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = [
    "RuleEvaluationResult",
    "MembershipFunction",
    "TriangularMF",
    "TrapezoidalMF",
    "FuzzyClause",
    "TSKRule",
    "TSKInferenceEngine",
]


class RuleEvaluationResult(NamedTuple):
    firing_strength: float
    consequent_value: float


class MembershipFunction(Protocol):
    def evaluate(self, crisp_value: float) -> float:
        """Computes the membership degree μ ∈ [0.0, 1.0]."""
        ...


class TriangularMF:
    __slots__: tuple[str, ...] = ("_left", "_center", "_right")
    _left: Final[float]
    _center: Final[float]
    _right: Final[float]

    def __init__(self, left: float, center: float, right: float) -> None:
        if not left <= center <= right:
            raise ValueError("Must satisfy condition: left <= center <= right")
        self._left = left
        self._center = center
        self._right = right

    @property
    def left(self) -> float:
        return self._left

    @property
    def center(self) -> float:
        return self._center

    @property
    def right(self) -> float:
        return self._right

    def evaluate(self, crisp_value: float) -> float:
        if crisp_value == self._center:
            return 1.0
        if crisp_value < self._left or crisp_value > self._right:
            return 0.0
        if crisp_value < self._center:
            return (crisp_value - self._left) / (self._center - self._left)
        return (self._right - crisp_value) / (self._right - self._center)

    @override
    def __repr__(self) -> str:
        return (
            f"TriangularMF(left={self._left:.2f}, "
            + f"center={self._center:.2f}, right={self._right:.2f})"
        )


class TrapezoidalMF:
    __slots__: tuple[str, ...] = (
        "_left_base",
        "_left_peak",
        "_right_peak",
        "_right_base",
    )
    _left_base: Final[float]
    _left_peak: Final[float]
    _right_peak: Final[float]
    _right_base: Final[float]

    def __init__(
        self,
        left_base: float,
        left_peak: float,
        right_peak: float,
        right_base: float,
    ) -> None:
        if not left_base <= left_peak <= right_peak <= right_base:
            raise ValueError(
                "Invalid trapezoidal point constraints configuration."
            )
        self._left_base = left_base
        self._left_peak = left_peak
        self._right_peak = right_peak
        self._right_base = right_base

    @property
    def left_base(self) -> float:
        return self._left_base

    @property
    def left_peak(self) -> float:
        return self._left_peak

    @property
    def right_peak(self) -> float:
        return self._right_peak

    @property
    def right_base(self) -> float:
        return self._right_base

    def evaluate(self, crisp_value: float) -> float:
        if crisp_value <= self._left_base or crisp_value >= self._right_base:
            return 0.0
        if self._left_peak <= crisp_value <= self._right_peak:
            return 1.0
        if crisp_value < self._left_peak:
            return (crisp_value - self._left_base) / (
                self._left_peak - self._left_base
            )
        return (self._right_base - crisp_value) / (
            self._right_base - self._right_peak
        )

    @override
    def __repr__(self) -> str:
        return (
            f"TrapezoidalMF(left_base={self._left_base:.2f}, "
            + f"left_peak={self._left_peak:.2f}, "
            + f"right_peak={self._right_peak:.2f}, "
            + f"right_base={self._right_base:.2f})"
        )


class FuzzyClause:
    __slots__: tuple[str, ...] = ("input_index", "membership_function")
    input_index: Final[int]
    membership_function: Final[MembershipFunction]

    def __init__(
        self,
        input_index: int,
        membership_function: MembershipFunction,
    ) -> None:
        self.input_index = input_index
        self.membership_function = membership_function

    @override
    def __repr__(self) -> str:
        return (
            f"FuzzyClause(input_index={self.input_index}, "
            + f"mf={self.membership_function})"
        )


class TSKRule:
    __slots__: tuple[str, ...] = (
        "_antecedents",
        "_consequent_coefficients",
        "_consequent_offset",
    )
    _antecedents: Final[list[FuzzyClause]]
    _consequent_coefficients: Final[list[float]]
    _consequent_offset: Final[float]

    def __init__(
        self,
        antecedents: list[FuzzyClause],
        consequent_coefficients: list[float],
        consequent_offset: float,
    ) -> None:
        self._antecedents = antecedents
        self._consequent_coefficients = consequent_coefficients
        self._consequent_offset = consequent_offset

    def evaluate(self, inputs: Sequence[float]) -> RuleEvaluationResult:
        firing_strength = 1.0
        for clause in self._antecedents:
            firing_strength *= clause.membership_function.evaluate(
                inputs[clause.input_index],
            )
            if firing_strength == 0.0:
                return RuleEvaluationResult(0.0, 0.0)

        consequent_value = self._consequent_offset
        for index, coefficient in enumerate(self._consequent_coefficients):
            consequent_value += coefficient * inputs[index]

        return RuleEvaluationResult(firing_strength, consequent_value)

    @override
    def __repr__(self) -> str:
        return (
            f"TSKRule(antecedents={self._antecedents}, "
            + f"coefficients={self._consequent_coefficients}, "
            + f"offset={self._consequent_offset:.2f})"
        )


class TSKInferenceEngine:
    __slots__: tuple[str, ...] = (
        "_rules_count",
        "_inputs_count",
        "_antecedent_map",
        "_membership_function_types",
        "_membership_function_params",
        "_coefficients",
        "_offsets",
        "_activation_masks",
    )

    _rules_count: Final[int]
    _inputs_count: Final[int]

    _antecedent_map: Final[npt.NDArray[np.intp]]
    _membership_function_types: Final[npt.NDArray[np.int8]]
    _membership_function_params: Final[npt.NDArray[np.float64]]

    _coefficients: Final[npt.NDArray[np.float64]]
    _offsets: Final[npt.NDArray[np.float64]]
    _activation_masks: Final[npt.NDArray[np.float64]]

    def __init__(
        self,
        rules_count: int,
        inputs_count: int,
        antecedent_map: npt.NDArray[np.intp],
        mf_types: npt.NDArray[np.int8],
        mf_params: npt.NDArray[np.float64],
        coefficients: npt.NDArray[np.float64],
        offsets: npt.NDArray[np.float64],
        activation_masks: npt.NDArray[np.float64],
    ) -> None:
        self._rules_count = rules_count
        self._inputs_count = inputs_count

        # Shape: (rules_count, inputs_count) -> MF pool index
        self._antecedent_map = antecedent_map

        # Shape: (pool_size,) where 0 = Triangular, 1 = Trapezoidal
        self._membership_function_types = mf_types
        # Shape: (pool_size, 4)
        self._membership_function_params = mf_params

        # Shape: (rules_count, inputs_count)
        self._coefficients = coefficients
        # Shape: (rules_count,)
        self._offsets = offsets
        # Shape: (rules_count,)
        self._activation_masks = activation_masks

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
        input_1d = np.asarray(inputs, dtype=np.float64)
        if input_1d.ndim != 1 or input_1d.shape[0] != self._inputs_count:
            raise ValueError(
                f"Expected 1D input of length {self._inputs_count}, "
                + f"got shape {input_1d.shape}."
            )
        batch_result = self.infer_batch(
            input_1d.reshape(1, self._inputs_count),
            fallback_default=fallback_default,
        )
        value = float(batch_result.item(0))
        if math.isnan(value) or math.isinf(value):
            return fallback_default
        return value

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

        t_left = params[np.newaxis, :, :, 0]
        t_center = params[np.newaxis, :, :, 1]
        t_right = params[np.newaxis, :, :, 2]

        triangular_denominator_left = np.maximum(t_center - t_left, 1e-10)
        triangular_denominator_right = np.maximum(t_right - t_center, 1e-10)

        triangular_mu = np.where(
            (x <= t_left) | (x >= t_right),
            0.0,
            np.where(
                x < t_center,
                (x - t_left) / triangular_denominator_left,
                (t_right - x) / triangular_denominator_right,
            ),
        )

        z_left_b = params[np.newaxis, :, :, 0]
        z_left_p = params[np.newaxis, :, :, 1]
        z_right_p = params[np.newaxis, :, :, 2]
        z_right_b = params[np.newaxis, :, :, 3]

        trapezoidal_denominator_left = np.maximum(z_left_p - z_left_b, 1e-10)
        trapezoidal_denominator_right = np.maximum(
            z_right_b - z_right_p,
            1e-10,
        )

        trapezoidal_mu = np.where(
            (x <= z_left_b) | (x >= z_right_b),
            0.0,
            np.where(
                (x >= z_left_p) & (x <= z_right_p),
                1.0,
                np.where(
                    x < z_left_p,
                    (x - z_left_b) / trapezoidal_denominator_left,
                    (z_right_b - x) / trapezoidal_denominator_right,
                ),
            ),
        )

        # clause_mu: (B, R, I)
        clause_mu = np.where(
            types[np.newaxis, :, :] == 0,  # pyright: ignore[reportAny]
            triangular_mu,
            trapezoidal_mu,
        )

        # Product t-norm across inputs per rule -> (B, R)
        raw_strengths: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
            np.prod(clause_mu, axis=2)
        )
        firing_strengths = (
            raw_strengths * self._activation_masks[np.newaxis, :]
        )
        firing_strengths = np.where(
            np.isnan(firing_strengths) | np.isinf(firing_strengths),
            0.0,
            firing_strengths,
        )

        # First-order TSK linear consequents per rule -> (B, R)
        consequents = (
            batch_array @ self._coefficients.T + self._offsets[np.newaxis, :]
        )
        consequents = np.where(
            np.isnan(consequents) | np.isinf(consequents),
            np.nan,
            consequents,
        )

        total_weights: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(firing_strengths, axis=1)  # (B,)
        weighted_sums: npt.NDArray[  # pyright: ignore[reportAny]
            np.float64
        ] = np.sum(firing_strengths * consequents, axis=1)  # (B,)

        safe_weights = np.where(
            total_weights == 0.0,  # pyright: ignore[reportAny]
            1.0,
            total_weights,
        )
        outputs = np.where(
            total_weights == 0.0,  # pyright: ignore[reportAny]
            fallback_default,
            weighted_sums / safe_weights,
        )
        outputs = np.where(
            np.isnan(outputs) | np.isinf(outputs),
            fallback_default,
            outputs,
        )
        return outputs

    @override
    def __repr__(self) -> str:
        return (
            f"TSKInferenceEngine(rules_count={self._rules_count}, "
            + f"inputs_count={self._inputs_count})"
        )
