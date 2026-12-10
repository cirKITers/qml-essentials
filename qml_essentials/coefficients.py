from __future__ import annotations
import sys
import math
import warnings
import itertools
from collections import defaultdict
import jax.numpy as jnp
from jax import random
from jax.core import Tracer
import numpy as np
from jax.scipy.stats import rankdata
from functools import reduce, lru_cache
from typing import List, Tuple, Optional, Any, Dict, Union

from qml_essentials.model import Model
from qml_essentials.pauli import PauliCircuit
from jaqsi.paulis import PauliWord

import logging

log = logging.getLogger(__name__)


class Coefficients:
    @classmethod
    def get_spectrum(
        cls,
        model: Model,
        mfs: Union[int, List[int]] = 1,
        mts: int = 1,
        shift=False,
        trim=False,
        numerical_cap: Optional[float] = -1,
        **kwargs,
    ) -> Tuple[jnp.ndarray, Union[jnp.ndarray, List[jnp.ndarray]]]:
        """
        Extracts the coefficients of a given model using a FFT (jnp-fft).

        Note that the coefficients are complex numbers, but the imaginary part
        of the coefficients should be very close to zero, since the expectation
        values of the Pauli operators are real numbers.

        It can perform oversampling in both the frequency and time domain
        using the `mfs` and `mts` arguments.

        Args:
            model (Model): The model to sample.
            mfs (Union[int, List[int]]): Multiplicator for the highest
                frequency. Either a single factor applied to every input
                feature, or one factor per input feature. Default is 1.
            mts (int): Multiplicator for the number of time samples. Default is 1.
            shift (bool): Whether to apply jnp-fftshift. Default is False.
            trim (bool): Whether to remove the Nyquist frequency if spectrum is even.
                Default is False.
            numerical_cap (Optional[float]): Numerical cap for the coefficients.
                If positive, coefficients with magnitude below the cap are
                zeroed. The frequency grid is left intact.
            kwargs (Any): Additional keyword arguments for the model function.

        Returns:
            Tuple[jnp.ndarray, Union[jnp.ndarray, List[jnp.ndarray]]]: The
            coefficients, with one leading axis per input feature, and the
            frequencies. For multiple input features, the frequencies are a
            list with one vector per input feature, independent of `shift`;
            for a single input feature, they are a single vector.

        Note:
            The FFT grid is built from the nominal `model.degree`, which does
            not account for frequency scaling via `enc_params` or
            `enc_pulse_params`. For a model whose effective frequencies exceed
            the nominal degree by a factor $s > 1$, choose `mfs` at least
            $\\lceil s \\rceil$ (e.g. `mfs=2` covers scalings up to 2),
            otherwise the scaled components alias.

            Multi-feature input (d >= 2) is supported for per-axis frequency
            vectors of different lengths (the generic case, since per-axis
            degrees need not coincide). The grid and the returned frequency
            labels follow the ij/C-order convention (meshgrid
            ``indexing="ij"``, flattened row-major, first input feature
            slowest). `trim` removes the Nyquist entry of each even-length axis
            at that axis's own position.

            Complex model outputs with a non-zero imaginary part raise a
            `ValueError`, as their spectrum is not real. Under `jax.jit`, this
            check is skipped.
        """
        kwargs.setdefault("force_mean", True)
        kwargs.setdefault("execution_type", "expval")

        coeffs, freqs = cls._fourier_transform(model, mfs=mfs, mts=mts, **kwargs)

        if trim:
            # Per-axis Nyquist removal: each frequency axis is trimmed at
            # its own length.
            for ax in range(model.n_input_feat):
                if coeffs.shape[ax] % 2 == 0:
                    nyquist = coeffs.shape[ax] // 2
                    coeffs = jnp.delete(coeffs, nyquist, axis=ax)
                    freqs[ax] = np.delete(freqs[ax], nyquist)

        if shift:
            coeffs = jnp.fft.fftshift(coeffs, axes=list(range(model.n_input_feat)))
            # per-axis shift: a global fftshift on the ragged list of
            # per-axis frequency vectors fails for multi-dim input
            freqs = [np.fft.fftshift(f) for f in freqs]

        if numerical_cap > 0:
            # set coeffs below threshold to zero
            coeffs = jnp.where(
                jnp.abs(coeffs) < numerical_cap,
                jnp.zeros_like(coeffs),
                coeffs,
            )

        if len(freqs) == 1:
            freqs = freqs[0]

        return coeffs, freqs

    @classmethod
    def _fourier_transform(
        cls, model: Model, mfs: Union[int, List[int]], mts: int, **kwargs: Any
    ) -> Tuple[jnp.ndarray, List]:
        # Per-axis oversampling: mfs may be a single integer factor (applied to
        # every axis) or one per input feature.
        mfs_axis = np.asarray(mfs)
        if not np.issubdtype(mfs_axis.dtype, np.integer):
            raise TypeError(f"mfs factors must be integers, got {mfs}")
        if mfs_axis.ndim == 0:
            mfs_axis = np.full(model.n_input_feat, mfs_axis)
        elif mfs_axis.shape != (model.n_input_feat,):
            raise ValueError(
                f"mfs must be an int or one factor per input feature "
                f"({model.n_input_feat}), got {mfs}"
            )

        # Create a frequency vector with as many frequencies as model degrees,
        # oversampled by mfs. NumPy keeps the grid size static under jax.jit.
        n_freqs: np.ndarray = np.array(
            [mfs_axis[i] * model.degree[i] for i in range(model.n_input_feat)]
        )

        # Stretch according to the number of frequencies. The integer sample
        # count avoids the extra sample a float-step arange can produce.
        inputs: List = [jnp.arange(mts * n) * (2 * jnp.pi / n) for n in n_freqs]

        # Grid in ij/C order: meshgrid(indexing="ij") stacked on the last axis
        # and flattened row-major, so the first input feature is the slowest
        # and the last the fastest. This keeps the flat ordering aligned with
        # the coefficient reshape, the frequency labels and the FFT axes, and
        # supports per-axis vectors of different lengths (the generic
        # multi-feature case).
        nd_inputs = jnp.stack(jnp.meshgrid(*inputs, indexing="ij"), axis=-1).reshape(
            -1, model.n_input_feat
        )

        # Output vector is not necessarily the same length as input.
        # The leading axes are the flattened frequency grid: reshape to the
        # per-axis sizes and drop the trailing axis if it has size 1 (e.g. a
        # single observable). A bare .squeeze() would also collapse size-1
        # frequency axes and misalign the FFT axes for degree-1 features.
        outputs = model(inputs=nd_inputs, **kwargs)
        outputs = outputs.reshape(
            *[inputs[i].shape[0] for i in range(model.n_input_feat)], -1
        )
        if outputs.shape[-1] == 1:
            outputs = outputs.squeeze(axis=-1)

        # Real outputs give a Hermitian spectrum by construction. The check of
        # complex outputs needs concrete values and is skipped under jax.jit.
        if (
            jnp.iscomplexobj(outputs)
            and not isinstance(outputs, Tracer)
            and not jnp.allclose(outputs.imag, 0.0, atol=1.0e-6)
        ):
            raise ValueError(
                "Spectrum is not real. Largest imaginary part of the outputs "
                f"is: {jnp.max(jnp.abs(outputs.imag))}"
            )

        coeffs = jnp.fft.fftn(outputs, axes=list(range(model.n_input_feat)))

        freqs = [
            np.fft.fftfreq(int(mts * n_freqs[i]), 1 / n_freqs[i])
            for i in range(model.n_input_feat)
        ]

        # Normalize by the frequency-grid size (the batch axis, if any, is
        # not part of the grid).
        return (
            coeffs / math.prod(outputs.shape[0 : model.n_input_feat]),
            freqs,
        )

    @classmethod
    def get_psd(cls, coeffs: jnp.ndarray) -> jnp.ndarray:
        """
        Calculates the power spectral density (PSD) from given Fourier coefficients.

        Args:
            coeffs (jnp.ndarray): The Fourier coefficients.

        Returns:
            jnp.ndarray: The power spectral density.
        """
        # TODO: if we apply trim=True in advance, this will be slightly wrong..

        def abs2(x):
            return x.real**2 + x.imag**2

        scale = 2.0 / (len(coeffs) ** 2)
        return scale * abs2(coeffs)

    @classmethod
    def evaluate_Fourier_series(
        cls,
        coefficients: jnp.ndarray,
        frequencies: jnp.ndarray,
        inputs: Union[jnp.ndarray, list, float],
    ) -> float:
        """
        Evaluate the function value of a Fourier series at one point.

        Args:
            coefficients (jnp.ndarray): Coefficients of the Fourier series.
            frequencies (jnp.ndarray): Corresponding frequencies.
            inputs (jnp.ndarray): Point at which to evaluate the function.
        Returns:
            float: The function value at the input point.
        """
        coefficients = jnp.asarray(coefficients)

        def flatten_grid(freq_axes):
            freq_axes = [jnp.asarray(freq) for freq in freq_axes]
            freq_grid = jnp.stack(jnp.meshgrid(*freq_axes, indexing="ij"), axis=-1)
            flat_frequencies = freq_grid.reshape(-1, len(freq_axes))
            flat_coefficients = coefficients.reshape(
                flat_frequencies.shape[0], *coefficients.shape[len(freq_axes) :]
            )
            return flat_coefficients, flat_frequencies

        if isinstance(frequencies, list):
            flat_coefficients, flat_frequencies = flatten_grid(frequencies)
        else:
            frequencies = jnp.asarray(frequencies)
            if frequencies.ndim == 1:
                flat_frequencies = frequencies[:, jnp.newaxis]
                flat_coefficients = coefficients.reshape(
                    flat_frequencies.shape[0], *coefficients.shape[1:]
                )
            else:
                n_features, n_axis_freqs = frequencies.shape
                is_axis_frequencies = (
                    coefficients.shape[:n_features] == (n_axis_freqs,) * n_features
                )

                if is_axis_frequencies:
                    flat_coefficients, flat_frequencies = flatten_grid(frequencies)
                else:
                    flat_frequencies = frequencies
                    flat_coefficients = coefficients.reshape(
                        flat_frequencies.shape[0], *coefficients.shape[1:]
                    )

        inputs = jnp.asarray(inputs)
        if inputs.ndim == 0:
            inputs = inputs.reshape(1, 1)
        elif inputs.ndim == 1:
            if flat_frequencies.shape[1] == 1:
                inputs = inputs[:, jnp.newaxis]
            elif inputs.shape[0] == flat_frequencies.shape[1]:
                inputs = inputs[jnp.newaxis, :]
            else:
                inputs = jnp.repeat(
                    inputs[:, jnp.newaxis], flat_frequencies.shape[1], axis=1
                )
        exponents = jnp.exp(1j * (inputs @ flat_frequencies.T))
        exp = jnp.tensordot(exponents, flat_coefficients, axes=([1], [0]))

        return jnp.squeeze(jnp.real(exp))


class FourierTree:
    """
    Sine-cosine tree representation for the algorithm by Nemkov et al.

    Computes the analytical Fourier coefficients/frequencies of a Pauli-Clifford
    circuit.  The symbolic structure of the tree (which Pauli rotations
    contribute sine/cosine factors to which leaf, and the leaf observables) is
    built once in NumPy; the parameter-dependent coefficients are then obtained
    with a small number of vectorised JAX operations, so the result remains
    jittable / differentiable with respect to the model parameters.

    The resulting spectrum is the d-dimensional set of frequency vectors,
    where $d$ is the input dimensionality.

    **Usage**:
    ```
    model = Model(...)
    tree = FourierTree(model)
    exp = tree()                          # expectation value
    coeff_list, freq_list = tree.get_spectrum()
    ```
    """

    def __init__(self, model: Model):
        """
        Tree initialisation, based on the Pauli-Clifford representation of a
        model.

        Args:
            model (Model): The Model, for which to build the tree.
        """
        self.model = model
        self.n_qubits = model.n_qubits

        # A single (de-batched) parameter set drives the whole tree.
        self._params = self._single_param_set(model.params)

        # Canonical Pauli-Clifford structure, recorded once at a fixed base
        # input.  The base value is irrelevant to the structure (it only sets
        # the rotation angles, not which Pauli words appear).
        base_inputs = np.ones(model.n_input_feat)
        operations, observables = self._build_canonical_tape(self._params, base_inputs)

        self.parameters = [
            jnp.squeeze(p) for p in PauliCircuit.get_parameters(operations)
        ]
        self.n_params = len(self.parameters)

        # Pauli generators of the (canonical) rotations, as symbolic words.
        self.pauli_words: List[PauliWord] = [
            PauliWord.from_operation(op, self.n_qubits) for op in operations
        ]

        # Cumulative X/Y support of the rotations[0..k] (for light-cone early
        # stopping).  cumulative_xy[k] is True on every qubit touched by an X/Y
        # generator in any rotation up to index k.
        self.cumulative_xy: List[np.ndarray] = []
        running = np.zeros(self.n_qubits, dtype=bool)
        for pw in self.pauli_words:
            running = np.logical_or(running, pw.xy_mask)
            self.cumulative_xy.append(running.copy())

        # Observable Pauli words (one tree root each).
        self.observable_words: List[PauliWord] = [
            PauliWord.from_operation(obs, self.n_qubits) for obs in observables
        ]

        # Identify the input-encoding columns, their feature, and integer
        # frequency scaling directly from the tape (no per-gate tagging).  Sets
        # ``input_indices``, ``all_input_indices``, ``input_scaling``,
        # ``var_positions`` and ``features``.
        self._detect_inputs(base_inputs)

        # The explicit leaf structure is built lazily: for deep circuits the
        # number of tree paths explodes combinatorially, while the canonical
        # form above (and the merged-state support DP) remain cheap.
        self._structure_built = False

    def _ensure_structure(self) -> None:
        """Build the explicit leaf/spectrum structure on first use."""
        if not self._structure_built:
            # Symbolic structure: per root (S, C, terms) leaf arrays ...
            self._build_leaf_arrays()
            # ... and the parameter-independent frequency/weight structure.
            self._build_spectrum_structure()
            self._structure_built = True

    def _single_param_set(self, params) -> jnp.ndarray:
        """De-batch the model parameters to the single set the tree describes.

        Models can carry batched parameters (e.g. after FCC sampling); the tree
        is defined for one set, so fall back to the first and warn.
        """
        params = jnp.asarray(params)
        if params.ndim > 2 and params.shape[0] > 1:
            warnings.warn(
                f"FourierTree supports a single parameter set; using the first "
                f"of {params.shape[0]} batched parameter sets.",
                UserWarning,
            )
            params = params[0]
        return params

    def _build_canonical_tape(self, params, inputs):
        """Record the circuit and transform it to Pauli-Clifford normal form.

        Returns the ``(operations, observables)`` of the canonical circuit
        (see :meth:`PauliCircuit.from_parameterised_circuit`).
        """
        params = self._single_param_set(params)
        inputs = self.model._inputs_validation(inputs)
        raw_tape = self.model.script.record(params=params, inputs=inputs)
        _, obs_list = self.model._build_obs()
        return PauliCircuit.from_parameterised_circuit(
            raw_tape, observables=obs_list, n_qubits=self.n_qubits
        )

    def _canonical_parameters(self, inputs) -> np.ndarray:
        """Recorded canonical rotation angles (1-D float array) for ``inputs``."""
        operations, _ = self._build_canonical_tape(self._params, inputs)
        return np.array(
            [float(jnp.squeeze(p)) for p in PauliCircuit.get_parameters(operations)]
        )

    def _detect_inputs(self, base_inputs: np.ndarray) -> None:
        r"""Infer the input-encoding columns directly from the tape (tag-free).

        Each encoding rotation applies an angle :math:`\omega_k\,x_f` that is
        linear in a single input feature :math:`x_f`, and Clifford commutation
        only multiplies a rotation generator by :math:`\pm 1`.  Every canonical
        rotation angle is therefore an affine function of the inputs, so
        perturbing one feature at a time and differencing the recorded angles
        isolates exactly the columns that depend on it, together with the
        signed scaling :math:`\omega_k` (rational for diagonal-Hamiltonian
        encodings such as Golomb).

        Sets :attr:`input_indices` (``{feature: [columns]}``),
        :attr:`all_input_indices`, :attr:`input_scaling` (per column, ``1`` for
        variational columns), :attr:`var_positions`, and :attr:`features`.

        Raises:
            NotImplementedError: If a rotation depends on more than one feature
                (the tree requires single-feature encodings).
        """
        tol = 1e-6
        d = self.model.n_input_feat
        base = np.asarray(base_inputs, dtype=float)
        p_base = np.array([float(p) for p in self.parameters])

        # response[f, k] = d(angle_k) / d(x_f), the linear response of column k.
        response = np.zeros((d, self.n_params))
        for f in range(d):
            step = base.copy()
            step[f] += 1.0
            response[f] = self._canonical_parameters(step) - p_base

        input_indices: Dict[int, list] = defaultdict(list)
        all_input_indices: List[int] = []
        scaling = np.ones(self.n_params, dtype=np.float64)
        for k in range(self.n_params):
            feats = np.flatnonzero(np.abs(response[:, k]) > tol)
            if feats.size == 0:
                continue  # variational column
            if feats.size > 1:
                raise NotImplementedError(
                    f"Rotation {k} depends on multiple input features "
                    f"{feats.tolist()}; the Fourier tree requires each encoding "
                    "rotation to be linear in a single feature."
                )
            f = int(feats[0])
            omega = float(response[f, k])
            # Scalings may be rational (e.g. diagonal-Hamiltonian / Golomb
            # encodings, whose per-Pauli-string scalings are dyadic rationals);
            # the integer-frequency model spectrum is recovered downstream.
            input_indices[f].append(k)
            all_input_indices.append(k)
            scaling[k] = omega

        self.input_indices = input_indices
        self.all_input_indices = all_input_indices
        self.input_scaling = scaling
        input_set = set(all_input_indices)
        self.var_positions = np.array(
            [i for i in range(self.n_params) if i not in input_set], dtype=np.int64
        )
        # Ordered list of input feature keys (d-dimensional spectrum).
        self.features = sorted(input_indices.keys())

    # Symbolic tree construction (NumPy)
    def _build_leaf_arrays(self) -> None:
        """Collect the tree leaves for every root into integer count matrices.

        For each root (observable) this produces:
            - ``S``: (n_leaves, n_params) sine-factor counts per parameter,
            - ``C``: (n_leaves, n_params) cosine-factor counts per parameter,
            - ``terms``: (n_leaves,) complex leaf constants ``<0|O_leaf|0>``.
        """
        self.leaf_arrays: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for obs_word in self.observable_words:
            leaves: List[Tuple[np.ndarray, np.ndarray, complex]] = []
            zeros = np.zeros(self.n_params, dtype=np.int64)
            self._collect_leaves(
                obs_word, self.n_params - 1, zeros.copy(), zeros.copy(), leaves
            )
            if leaves:
                S = np.stack([leaf[0] for leaf in leaves])
                C = np.stack([leaf[1] for leaf in leaves])
                terms = np.array([leaf[2] for leaf in leaves], dtype=np.complex128)
            else:
                S = np.zeros((0, self.n_params), dtype=np.int64)
                C = np.zeros((0, self.n_params), dtype=np.int64)
                terms = np.zeros(0, dtype=np.complex128)
            self.leaf_arrays.append((S, C, terms))

    def _collect_leaves(
        self,
        observable: PauliWord,
        pauli_idx: int,
        sin_counts: np.ndarray,
        cos_counts: np.ndarray,
        leaves: List[Tuple[np.ndarray, np.ndarray, complex]],
    ) -> None:
        """Recursively enumerate the leaves of the coefficient tree.

        The incoming sine/cosine factor (from the parent edge) is already
        accumulated into ``sin_counts``/``cos_counts``.  This fuses the tree
        construction and leaf traversal of the original implementation into a
        single NumPy pass (no per-node JAX scatter updates).
        """
        if self._early_stopping_possible(pauli_idx, observable):
            return

        # Skip trailing Pauli rotations that commute with the observable.
        while pauli_idx >= 0:
            last = self.pauli_words[pauli_idx]
            if not observable.commutes_with(last):
                break
            pauli_idx -= 1
        else:  # leaf reached
            term = observable.zero_expectation()
            if term != 0:
                leaves.append((sin_counts, cos_counts, term))
            return

        last = self.pauli_words[pauli_idx]

        # Left child: cosine factor for this parameter, same observable.
        cos_left = cos_counts.copy()
        cos_left[pauli_idx] += 1
        self._collect_leaves(
            observable, pauli_idx - 1, sin_counts.copy(), cos_left, leaves
        )

        # Right child: sine factor, observable becomes  P . O.
        sin_right = sin_counts.copy()
        sin_right[pauli_idx] += 1
        self._collect_leaves(
            last.compose(observable),
            pauli_idx - 1,
            sin_right,
            cos_counts.copy(),
            leaves,
        )

    def _early_stopping_possible(self, pauli_idx: int, observable: PauliWord) -> bool:
        """Whether a node can be discarded (all reachable expectations vanish).

        Mirrors the criterion of Nemkov et al. (light cone): a qubit on which
        the observable carries an X/Y must be covered by an X/Y generator of
        some remaining rotation (rotations[0..pauli_idx]); otherwise that X/Y can
        never be rotated into a diagonal term and the whole node contributes
        zero.  Equivalently, the node survives iff every qubit is either I/Z in
        the observable or covered by the cumulative rotation X/Y support.
        """
        obs_iz = np.logical_not(observable.xy_mask)
        combined = np.logical_or(obs_iz, self.cumulative_xy[pauli_idx]).all()
        return not bool(combined)

    # Frequency / weight structure (NumPy, parameter independent)
    def _build_spectrum_structure(self) -> None:
        """Build, per root, the frequency vectors and the (n_freq, n_leaves)
        weight matrix ``W`` such that ``coeffs = W @ (terms * variational)``.
        """
        self.freqs_per_root: List[np.ndarray] = []
        self.weights_per_root: List[np.ndarray] = []
        d = len(self.features)

        for S, C, _ in self.leaf_arrays:
            n_leaves = S.shape[0]
            freq_to_col: Dict[tuple, np.ndarray] = defaultdict(
                lambda: np.zeros(n_leaves, dtype=np.complex128)
            )
            for leaf in range(n_leaves):
                # One expansion factor per *active* input column, each carrying
                # its feature axis and integer frequency scaling.  Per leaf a
                # column contributes at most one sin/cos factor (square-free),
                # but different columns of the same feature may carry different
                # scalings, so they are expanded individually and convolved
                # rather than aggregating counts (which would assume a common
                # unit scaling).
                col_factors: List[List[Tuple[int, float, float]]] = []
                half_exp = 0
                for axis, feat in enumerate(self.features):
                    for k in self.input_indices[feat]:
                        s = int(S[leaf, k])
                        c = int(C[leaf, k])
                        if s == 0 and c == 0:
                            continue
                        half_exp += s + c
                        w_k = float(self.input_scaling[k])
                        col_factors.append(
                            [
                                (axis, o * w_k, wt)
                                for o, wt in self._binomial_terms(s, c)
                            ]
                        )
                half = 0.5**half_exp

                if d == 0:
                    freq_to_col[(0,)][leaf] += half
                    continue

                if not col_factors:
                    freq_to_col[(0,) * d][leaf] += half
                    continue

                for combo in itertools.product(*col_factors):
                    omega = [0.0] * d
                    weight = half
                    for axis, o, wt in combo:
                        omega[axis] += o
                        weight *= wt
                    # Snap to a tolerance so dyadic-rational contributions that
                    # are numerically equal share a single frequency key.
                    key = tuple(round(v, 9) for v in omega)
                    freq_to_col[key][leaf] += weight

            if freq_to_col:
                omegas = sorted(freq_to_col.keys())
                W = np.stack([freq_to_col[o] for o in omegas])  # (n_freq, n_leaves)
                freqs = np.array(omegas, dtype=float)  # (n_freq, d)
                # Diagonal-Hamiltonian (Golomb) encodings produce rational
                # per-rotation scalings but integer model frequencies; snap to
                # int64 when every entry is integral so integer-encoding
                # consumers are unchanged, otherwise keep the rational floats.
                rounded = np.rint(freqs)
                if np.all(np.abs(freqs - rounded) < 1e-6):
                    freqs = rounded.astype(np.int64)
            else:
                freqs = np.zeros((1, max(d, 1)), dtype=np.int64)
                W = np.zeros((1, n_leaves), dtype=np.complex128)

            # Collapse to 1-D frequency array for the single-feature case.
            if freqs.shape[1] == 1:
                freqs = freqs[:, 0]
            self.freqs_per_root.append(freqs)
            # Keep W in NumPy complex128: its entries are dyadic rationals
            # (binomial weights x 0.5^k x i^m), which are exact in float64 --
            # this allows exact symbolic zero-tests in get_exact_support.
            self.weights_per_root.append(W)

    @staticmethod
    def _binomial_terms(s: int, c: int) -> List[Tuple[int, float]]:
        """Expand ``cos^c (i sin)^s`` in ``e^{i omega x}`` (without the 0.5 factor).

        Returns a list of ``(omega, weight)`` with
        ``omega = 2a + 2b - s - c`` and ``weight = C(s,a) C(c,b) (-1)^{s-a}``.
        """
        terms = []
        for a in range(s + 1):
            for b in range(c + 1):
                weight = math.comb(s, a) * math.comb(c, b) * (-1) ** (s - a)
                terms.append((2 * a + 2 * b - s - c, float(weight)))
        return terms

    # Vectorised numeric evaluation (JAX)
    @staticmethod
    def _safe_pow(base: jnp.ndarray, exp: jnp.ndarray) -> jnp.ndarray:
        """Elementwise ``base ** exp`` for real base and non-negative integer
        exponents, correct for negative bases (avoids ``log`` of negatives).

        Args:
            base: real array of shape ``(n,)``.
            exp: integer array of shape ``(n_leaves, n)``.
        """
        mag = jnp.abs(base)[None, :] ** exp
        sign = jnp.where(exp % 2 == 0, 1.0, jnp.sign(base)[None, :])
        return sign * mag

    _I_POW = None  # set lazily to jnp.array([1, 1j, -1, -1j])

    def _leaf_factors(
        self, S: np.ndarray, C: np.ndarray, columns: np.ndarray
    ) -> jnp.ndarray:
        """Per-leaf product ``prod_i cos(theta_i)^{C} (i sin(theta_i))^{S}`` over
        the given parameter ``columns`` (vectorised over leaves).
        """
        if FourierTree._I_POW is None:
            FourierTree._I_POW = jnp.array([1, 1j, -1, -1j])

        if S.shape[0] == 0:
            return jnp.zeros(0, dtype=jnp.complex64)

        theta = jnp.stack([self.parameters[i] for i in columns])
        S_sub = jnp.asarray(S[:, columns])
        C_sub = jnp.asarray(C[:, columns])

        cos_part = self._safe_pow(jnp.cos(theta), C_sub)
        sin_mag = self._safe_pow(jnp.sin(theta), S_sub)
        i_part = FourierTree._I_POW[S_sub % 4]
        return jnp.prod(cos_part * sin_mag * i_part, axis=1)

    def __call__(
        self,
        params: Optional[jnp.ndarray] = None,
        inputs: Optional[jnp.ndarray] = None,
        **kwargs,
    ) -> jnp.ndarray:
        """
        Evaluate the expectation value(s) of the model's observables via the
        sine-cosine tree (equivalent to the circuit expectation).

        Args:
            params (Optional[jnp.ndarray]): Model parameters. Defaults to the
                model's parameters.
            inputs (Optional[jnp.ndarray]): Inputs to the circuit. Defaults to 1.

        Returns:
            jnp.ndarray: Expectation value per observable (or their mean if
                ``force_mean`` is set).

        Raises:
            NotImplementedError: For execution types other than "expval" or when
                noise is requested.
        """
        params = (
            self.model._params_validation(params)
            if params is not None
            else self.model.params
        )
        inputs = (
            self.model._inputs_validation(inputs)
            if inputs is not None
            else self.model._inputs_validation(1.0)
        )

        if kwargs.get("execution_type", "expval") != "expval":
            raise NotImplementedError(
                f'Currently, only "expval" execution type is supported when '
                f"building FourierTree. Got {kwargs.get('execution_type', 'expval')}."
            )
        if kwargs.get("noise_params", None) is not None:
            raise NotImplementedError(
                "Currently, noise is not supported when building FourierTree."
            )

        # Re-derive the (canonical) parameter values for the requested inputs;
        # the tree structure (leaf arrays) is unchanged.
        operations, _ = self._build_canonical_tape(params, inputs)
        self.parameters = [
            jnp.squeeze(p) for p in PauliCircuit.get_parameters(operations)
        ]

        self._ensure_structure()
        all_columns = np.arange(self.n_params, dtype=np.int64)
        results = []
        for S, C, terms in self.leaf_arrays:
            factors = self._leaf_factors(S, C, all_columns)
            results.append(jnp.real(jnp.sum(jnp.asarray(terms) * factors)))
        results = jnp.array(results)

        if kwargs.get("force_mean", False):
            return jnp.mean(results)
        return results

    def get_spectrum(
        self, force_mean: bool = False
    ) -> Tuple[List[jnp.ndarray], List[jnp.ndarray]]:
        """
        Compute the Fourier spectrum (coefficients and frequencies) of the tree.

        Args:
            force_mean (bool, optional): Average the coefficients over all
                observables (roots). Defaults to False.

        Returns:
            Tuple[List[jnp.ndarray], List[jnp.ndarray]]:
                - List of coefficients, one entry per observable (root).
                - List of corresponding frequencies, one entry per root.
                When ``force_mean`` is set, both lists have a single entry.
        """
        self._ensure_structure()
        per_root_coeffs: List[jnp.ndarray] = []
        for (S, C, terms), W in zip(self.leaf_arrays, self.weights_per_root):
            leaf_const = jnp.asarray(terms) * self._leaf_factors(
                S, C, self.var_positions
            )
            per_root_coeffs.append(jnp.asarray(W) @ leaf_const)

        return self._combine_roots(per_root_coeffs, self.freqs_per_root, force_mean)

    def get_exact_support(self, method: str = "tree") -> List[np.ndarray]:
        r"""Symbolically derive the exact frequency support (no sampling).

        A frequency :math:`\omega` belongs to the exact spectrum iff its
        coefficient :math:`c_\omega(\theta) = \sum_l W_{\omega l}\,
        \text{term}_l\, v_l(\theta)` is not identically zero in the
        variational parameters :math:`\theta`.

        Two methods are available:

        - ``"tree"`` (default, fully exact): enumerates the explicit tree
          leaves.  Because the branch index strictly decreases along every tree
          path, each parameter contributes **at most one** sine *or* cosine
          factor per leaf (:math:`S_{li}, C_{li} \in \{0, 1\}`).  Every
          variational leaf factor :math:`v_l` is therefore a *square-free*
          monomial over :math:`\{1, \cos\theta_i, i\sin\theta_i\}`, and
          monomials with distinct signatures are linearly independent functions
          (no :math:`\cos^2 + \sin^2` identities can arise without squares).
          Hence

          .. math::
              c_\omega \equiv 0 \iff \sum_{l \in g} W_{\omega l}\,\text{term}_l
              = 0 \quad \text{for every signature group } g.

          Since all involved quantities are dyadic rationals times
          :math:`\{\pm 1, \pm i\}`, the group sums are exact in float64 and the
          zero-test is exact.  The number of leaves can however grow
          exponentially with circuit depth.

        - ``"dp"`` (scalable): merges tree nodes with identical
          ``(rotation index, observable)`` — at most ``n_params * 4^n_qubits``
          states — and tracks, per state, the achievable per-feature sine/cosine
          count vectors ``(s_f, c_f)`` as a mixed-radix bitmask.  Each feature's
          support is the union of the (exact) expansion supports of
          :math:`\cos^{c_f} x_f\, (i \sin x_f)^{s_f}`, and the model support is
          their Cartesian product across features.  This is exact per tree path
          (including interior zero coefficients of the expansions), but unlike
          ``"tree"`` it cannot detect coefficients that cancel identically
          *across* paths with identical variational signatures (e.g. directly
          repeated encodings).  It therefore yields a tight superset in such
          corner cases.  Supports any number of input features, but requires
          unit-magnitude input scaling: per-gate :math:`|\omega| \neq 1`
          scalings (e.g. Golomb encodings) are rejected — use ``"tree"``.

        Args:
            method (str): ``"tree"`` (fully exact) or ``"dp"`` (scalable).

        Returns:
            List[np.ndarray]: For each observable (root), the frequency vectors
            with not-identically-zero coefficient — shape ``(n_freq,)`` for a
            single input feature, ``(n_freq, n_features)`` otherwise.
        """
        if method == "dp":
            return self._support_dp()
        if method != "tree":
            raise ValueError(f"Unknown method '{method}'. Use 'tree' or 'dp'.")

        self._ensure_structure()
        supports = []
        for (S, C, terms), W, freqs in zip(
            self.leaf_arrays, self.weights_per_root, self.freqs_per_root
        ):
            freqs = np.asarray(freqs)
            n_leaves = S.shape[0]
            if n_leaves == 0:
                supports.append(freqs[:0])
                continue

            # Group leaves by their variational sine/cosine signature.
            signature = np.hstack([S[:, self.var_positions], C[:, self.var_positions]])
            _, groups = np.unique(signature, axis=0, return_inverse=True)
            n_groups = int(groups.max()) + 1

            # Per-group sums of W[omega, l] * term_l, accumulated exactly.
            contrib = (W * terms[None, :]).T  # (n_leaves, n_freq)
            group_sums = np.zeros((n_groups, W.shape[0]), dtype=np.complex128)
            np.add.at(group_sums, groups, contrib)

            mask = (np.abs(group_sums) > 1e-12).any(axis=0)  # (n_freq,)
            supports.append(freqs[mask])
        return supports

    def _support_dp(self) -> List[np.ndarray]:
        """Merged-state dynamic program for the frequency support.

        Instead of enumerating all (worst-case exponentially many) tree paths,
        nodes are merged on ``(rotation index, bare observable)``.  Each state
        stores the set of achievable per-axis count vectors
        ``(c_0, s_0, ..., c_{d-1}, s_{d-1})`` as a mixed-radix bitmask (one
        digit per feature sine/cosine count), so transitions are O(1) big-int
        operations.  See :meth:`get_exact_support` for semantics and
        limitations.
        """
        # Count aggregation is valid as long as every input rotation has
        # unit-magnitude scaling.  A Clifford-commutation sign flip (scaling -1)
        # leaves the frequency support unchanged -- cos is even and sin odd, so
        # the sign only flips the coefficient, which the support ignores -- but a
        # genuine per-gate scaling (|omega| != 1, e.g. Golomb / heterogeneous
        # frequencies) cannot be represented by sin/cos counts.
        if self.all_input_indices and np.any(
            np.abs(self.input_scaling[self.all_input_indices]) != 1
        ):
            raise NotImplementedError(
                "The 'dp' support method does not support non-unit input "
                "frequency scaling (it aggregates sin/cos counts and cannot "
                "represent per-gate scalings); use method='tree'."
            )

        n = self.n_qubits
        d = len(self.features)
        # Pack the achievable per-axis sine/cosine counts into one big-int as a
        # mixed-radix bitmask over (c_0, s_0, ..., c_{d-1}, s_{d-1}).  Axis a's
        # counts range 0..n_a (n_a input rotations encode feature a), so each
        # digit has radix n_a + 1; a left-shift by a digit's place value
        # increments that count, OR is set-union.  (For d == 1 this reduces to
        # shift_c = 1, shift_s = n_inp + 1, i.e. the flat (s, c) layout.)
        ranges = [len(self.input_indices[self.features[a]]) + 1 for a in range(d)]
        shift_c = [0] * d
        shift_s = [0] * d
        place = 1
        for a in range(d):
            shift_c[a] = place
            place *= ranges[a]
            shift_s[a] = place
            place *= ranges[a]
        # Feature axis of each input rotation (-1 if variational), in the same
        # enumerate(self.features) order the tree method uses for its axes.
        axis_of_col = np.full(self.n_params, -1, dtype=np.int64)
        for a in range(d):
            for k in self.input_indices[self.features[a]]:
                axis_of_col[k] = a

        def encode(word: PauliWord) -> Tuple[int, int]:
            x = z = 0
            for q in range(n):
                x |= int(word.x[q]) << q
                z |= int(word.z[q]) << q
            return x, z

        paulis = [encode(w) for w in self.pauli_words]
        cum_xy = []
        running = 0
        for xp, _ in paulis:
            running |= xp
            cum_xy.append(running)

        def parity(v: int) -> int:
            return bin(v).count("1") & 1

        def dp(idx: int, xo: int, zo: int, memo: dict) -> int:
            # Light-cone early stopping (cf. _early_stopping_possible).
            if idx >= 0 and (xo & ~cum_xy[idx]):
                return 0
            # Skip trailing rotations that commute with the observable.
            while idx >= 0:
                xp, zp = paulis[idx]
                if parity(xo & zp) ^ parity(zo & xp):
                    break
                idx -= 1
            else:  # leaf: counts (s=0, c=0) iff the observable is diagonal
                return 1 if xo == 0 else 0
            key = (idx, xo, zo)
            hit = memo.get(key)
            if hit is not None:
                return hit
            xp, zp = paulis[idx]
            cos_child = dp(idx - 1, xo, zo, memo)
            sin_child = dp(idx - 1, xo ^ xp, zo ^ zp, memo)
            a = int(axis_of_col[idx])
            if a >= 0:
                # Active input gate: cosine increments c_a, sine increments s_a.
                val = (cos_child << shift_c[a]) | (sin_child << shift_s[a])
            else:
                val = cos_child | sin_child
            memo[key] = val
            return val

        # Recursion depth is bounded by the number of rotations.
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, self.n_params + 1000))
        try:
            supports = []
            for obs in self.observable_words:
                memo: dict = {}
                xo, zo = encode(obs)
                mask = dp(self.n_params - 1, xo, zo, memo)
                supports.append(self._dp_mask_to_support(mask, d, ranges))
        finally:
            sys.setrecursionlimit(old_limit)
        return supports

    def _dp_mask_to_support(self, mask: int, d: int, ranges: List[int]) -> np.ndarray:
        """Decode a count bitmask (see :meth:`_support_dp`) into a frequency
        support.  Each set bit is a per-axis count vector ``(c_a, s_a)``; the
        per-axis expansion supports are combined across axes (Cartesian
        product) and unioned over all bits.

        Returns an ``(n_freq, d)`` array, collapsed to 1-D for ``d <= 1`` to
        match :meth:`get_exact_support` with ``method="tree"`` (``d == 0`` keeps
        only the DC term).
        """
        tupleset: set = set()
        while mask:
            bit = mask & -mask
            i = bit.bit_length() - 1
            rem = i
            axis_freqs = []
            for a in range(d):
                c_a = rem % ranges[a]
                rem //= ranges[a]
                s_a = rem % ranges[a]
                rem //= ranges[a]
                axis_freqs.append(sorted(self._expansion_support(s_a, c_a)))
            tupleset.update(itertools.product(*axis_freqs))
            mask ^= bit

        if d >= 2:
            if not tupleset:
                return np.empty((0, d), dtype=np.int64)
            return np.array(sorted(tupleset), dtype=np.int64)
        # d in {0, 1}: collapse to a 1-D frequency array.
        flat = sorted(t[0] for t in tupleset) if d == 1 else ([0] if tupleset else [])
        return np.array(flat, dtype=np.int64)

    @staticmethod
    @lru_cache(maxsize=None)
    def _expansion_support(s: int, c: int) -> frozenset:
        r"""Frequencies with non-zero coefficient in :math:`\cos^c x (i\sin x)^s`.

        Computed exactly with integer arithmetic via the polynomial
        :math:`(t - 1)^s (t + 1)^c` (with :math:`t = e^{2ix}` up to a shift);
        interior coefficients can vanish, e.g. :math:`\cos x \sin x` only
        contains :math:`\pm 2`.
        """
        coeffs = [1]
        for _ in range(s):  # multiply by (t - 1)
            new = [0] * (len(coeffs) + 1)
            for i, a in enumerate(coeffs):
                new[i + 1] += a
                new[i] -= a
            coeffs = new
        for _ in range(c):  # multiply by (t + 1)
            new = [0] * (len(coeffs) + 1)
            for i, a in enumerate(coeffs):
                new[i + 1] += a
                new[i] += a
            coeffs = new
        m = s + c
        return frozenset(2 * k - m for k, a in enumerate(coeffs) if a != 0)

    def _combine_roots(
        self,
        per_root_coeffs: List[jnp.ndarray],
        per_root_freqs: List[np.ndarray],
        force_mean: bool,
    ) -> Tuple[List[jnp.ndarray], List[jnp.ndarray]]:
        """Assemble the per-root spectra, optionally averaging over roots."""
        if not force_mean:
            coefficients = [jnp.asarray(c) for c in per_root_coeffs]
            frequencies = [jnp.asarray(f) for f in per_root_freqs]
            return coefficients, frequencies

        # Average over roots on the union of all frequency vectors.  Keys are
        # snapped to a tolerance so rational frequencies dedup robustly.
        accum: Dict[tuple, complex] = defaultdict(complex)
        for coeffs, freqs in zip(per_root_coeffs, per_root_freqs):
            freqs_np = np.asarray(freqs)
            for k in range(freqs_np.shape[0]):
                key = (
                    (round(float(freqs_np[k]), 9),)
                    if freqs_np.ndim == 1
                    else tuple(round(float(v), 9) for v in freqs_np[k])
                )
                accum[key] += complex(coeffs[k])
        n_roots = max(len(per_root_coeffs), 1)
        keys = sorted(accum.keys())
        mean_coeffs = jnp.array([accum[k] / n_roots for k in keys])
        freq_arr = np.array(keys, dtype=float)
        rounded = np.rint(freq_arr)
        if np.all(np.abs(freq_arr - rounded) < 1e-6):
            freq_arr = rounded.astype(np.int64)
        if freq_arr.shape[1] == 1:
            freq_arr = freq_arr[:, 0]
        return [mean_coeffs], [jnp.asarray(freq_arr)]


class FCC:
    @classmethod
    def get_fcc(
        cls,
        model: Model,
        n_samples: int,
        random_key: Optional[random.PRNGKey] = None,
        method: Optional[str] = "pearson",
        scale: Optional[bool] = False,
        weight: Optional[bool] = False,
        trim_redundant: Optional[bool] = True,
        **kwargs,
    ) -> float:
        """
        Shortcut method to get just the FCC.
        This includes
        1. What is done in `get_fourier_fingerprint`:
            1. Calculating the coefficients (using `n_samples`)
            2. Correlating the result from 1) using `method`
            3. Weighting the correlation matrix (if `weight` is True)
            4. Remove redundancies
        2. What is done in `calculate_fcc`:
            1. Absolute of the fingerprint
            2. Average

        Args:
            model (Model): The QFM model
            n_samples (int): Number of samples to calculate average of coefficients
            random_key (Optional[random.PRNGKey]): JAX random key for parameter
                initialization. If None, uses the model's internal random key.
            method (Optional[str], optional): Correlation method. Supported values are
                "pearson", "complex_pearson", "spearman", and "covariance".
                Defaults to "pearson".
            scale (Optional[bool], optional): Whether to scale the number of samples.
                Defaults to False.
            weight (Optional[bool], optional): Whether to weight the correlation matrix.
                Defaults to False.
            trim_redundant (Optional[bool], optional): Whether to remove redundant
                correlations. Defaults to True.
            **kwargs (Any): Additional keyword arguments for the model function.

        Returns:
            float: The FCC
        """

        # Memory-efficient fast path
        if trim_redundant and not weight:
            _, coeffs, freqs = cls._calculate_coefficients(
                model, n_samples, random_key, scale, **kwargs
            )
            coeffs_flat = coeffs.reshape(-1, coeffs.shape[-1])
            pos_idx = cls._drop_pruned(cls._calculate_mask(freqs), coeffs_flat)
            coeffs_sub = coeffs_flat[pos_idx]

            fp = cls._correlate(coeffs_sub.transpose(), method=method)
            abs_fp = jnp.abs(fp)
            diag = jnp.abs(jnp.diagonal(fp))

            total_sum = jnp.nansum(abs_fp)
            total_count = jnp.sum(jnp.isfinite(abs_fp))
            diag_sum = jnp.nansum(diag)
            diag_count = jnp.sum(jnp.isfinite(diag))

            lower_sum = (total_sum - diag_sum) / 2.0
            lower_count = (total_count - diag_count) / 2.0
            return lower_sum / lower_count

        fourier_fingerprint, _, _ = cls.get_fourier_fingerprint(
            model,
            n_samples,
            random_key,
            method,
            scale,
            weight,
            trim_redundant=trim_redundant,
            **kwargs,
        )

        return cls.calculate_fcc(fourier_fingerprint)

    @classmethod
    def get_fourier_fingerprint(
        cls,
        model: Model,
        n_samples: int,
        random_key: Optional[random.PRNGKey] = None,
        method: Optional[str] = "pearson",
        scale: Optional[bool] = False,
        weight: Optional[bool] = False,
        trim_redundant: Optional[bool] = True,
        nan_to_one: Optional[bool] = False,
        **kwargs: Any,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Shortcut method to get just the fourier fingerprint.
        This includes
        1. Calculating the coefficients (using `n_samples`)
        2. Correlating the result from 1) using `method`
        3. Weighting the correlation matrix (if `weight` is True)
        4. Remove redundancies (if `trim_redundant` is True)

        Args:
            model (Model): The QFM model
            n_samples (int): Number of samples to calculate average of coefficients
            random_key (Optional[random.PRNGKey]): JAX random key for parameter
                initialization. If None, uses the model's internal random key.
            method (Optional[str], optional): Correlation method. Supported values are
                "pearson", "complex_pearson", "spearman", and "covariance".
                Defaults to "pearson".
            scale (Optional[bool], optional): Whether to scale the number of samples.
                Defaults to False.
            weight (Optional[bool], optional): Whether to weight the correlation matrix.
                Defaults to False.
            trim_redundant (Optional[bool], optional): Whether to remove redundant
                correlations. Defaults to True.
            nan_to_one (Optional[bool], optional): Whether to set nan to 1.
                Defaults to False.
            **kwargs: Additional keyword arguments for the model function.

        Returns:
            Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: The fourier
            fingerprint, the corresponding frequency indices and the
            corresponding coefficients. If `trim_redundant` is True the
            frequencies are returned as a `(row_freqs, col_freqs)` tuple that
            labels the two (redundancy-trimmed) matrix axes and the
            coefficients as a matching `(row_coeffs, col_coeffs)` tuple whose
            rows align with those frequencies; otherwise the frequencies as
            given by `Coefficients.get_spectrum` (a 1-D vector for one input
            feature, a list of per-axis vectors otherwise) and the full
            coefficient array are returned. Under `jax.jit`, all-NaN rows
            and columns are kept, so the shape does not depend on the values.
            Frequencies pruned by `numerical_cap` are dropped; where the
            shape cannot change (several input features without
            `trim_redundant`, or under `jax.jit`), their coefficients are NaN
            instead.
        """
        _, coeffs, freqs = cls._calculate_coefficients(
            model, n_samples, random_key, scale, **kwargs
        )

        # Flatten all frequency axes; the last axis is the sample axis.
        # `_calculate_mask` returns flat indices in C order, matching this
        # reshape.
        coeffs_flat = coeffs.reshape(-1, coeffs.shape[-1])

        # Memory-efficient path: only the non-negative frequencies are
        # correlated, so no correlation is computed and then discarded
        if trim_redundant:
            pos_idx = cls._drop_pruned(cls._calculate_mask(freqs), coeffs_flat)
            pos_freqs = cls._flat_frequencies(freqs)[pos_idx]
            coeffs_sub = coeffs_flat[pos_idx]

            fourier_fingerprint = cls._correlate(coeffs_sub.transpose(), method=method)

            if nan_to_one:
                fourier_fingerprint = cls._nan_to_one(fourier_fingerprint, coeffs_sub)

            # perform weighting if requested
            if weight:
                fourier_fingerprint = cls._weighting_mean(
                    fourier_fingerprint, coeffs_sub
                )

            M = fourier_fingerprint.shape[0]
            lower_tri_mask = jnp.tri(M, k=-1, dtype=bool)
            fourier_fingerprint = jnp.where(
                lower_tri_mask, fourier_fingerprint, jnp.nan
            )

            if isinstance(fourier_fingerprint, Tracer):
                # Dropping all-NaN rows/cols needs concrete values; under
                # jax.jit the NaN-padded fingerprint is kept.
                row_mask = col_mask = np.ones(M, dtype=bool)
            else:
                row_mask = jnp.any(jnp.isfinite(fourier_fingerprint), axis=1)
                col_mask = jnp.any(jnp.isfinite(fourier_fingerprint), axis=0)
            fourier_fingerprint = fourier_fingerprint[row_mask][:, col_mask]

            return (
                fourier_fingerprint,
                (pos_freqs[row_mask], pos_freqs[col_mask]),
                (coeffs_sub[row_mask], coeffs_sub[col_mask]),
            )

        fourier_fingerprint = cls._correlate(coeffs_flat.transpose(), method=method)

        if nan_to_one:
            fourier_fingerprint = cls._nan_to_one(fourier_fingerprint, coeffs_flat)

        # perform weighting if requested
        fourier_fingerprint = (
            cls._weighting_mean(fourier_fingerprint, coeffs)
            if weight
            else fourier_fingerprint
        )

        return fourier_fingerprint, freqs, coeffs

    @staticmethod
    def _drop_pruned(idx: np.ndarray, coeffs_flat: jnp.ndarray) -> np.ndarray:
        """
        Drop the flat indices of frequencies pruned by `numerical_cap` (NaN
        in every sample), so they do not enter the correlation. Under jax.jit
        they are kept, as the shape must not depend on the values.

        Args:
            idx (np.ndarray): Flat frequency indices
            coeffs_flat (jnp.ndarray): Coefficients of all flat frequencies,
                with the sample axis last

        Returns:
            np.ndarray: The indices of the frequencies that were not pruned
        """
        if isinstance(coeffs_flat, Tracer):
            return idx
        pruned = jnp.all(jnp.isnan(coeffs_flat[idx]), axis=-1)
        return idx[~np.asarray(pruned)]

    @staticmethod
    def _nan_to_one(
        fourier_fingerprint: jnp.ndarray, coeffs_flat: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Set undefined correlations to one. Frequencies without any defined
        coefficient (pruned by `numerical_cap` where they cannot be dropped)
        stay NaN, as they are dropped from the fingerprint otherwise.

        Args:
            fourier_fingerprint (jnp.ndarray): Correlation matrix
            coeffs_flat (jnp.ndarray): Coefficients of the matrix rows, with
                the sample axis last
        """
        pruned = jnp.all(jnp.isnan(coeffs_flat), axis=-1)
        return jnp.where(
            jnp.isnan(fourier_fingerprint) & ~pruned[:, None] & ~pruned[None, :],
            1.0,
            fourier_fingerprint,
        )

    @classmethod
    def calculate_fcc(
        cls,
        fourier_fingerprint: jnp.ndarray,
    ) -> float:
        """
        Method to calculate the FCC based on an existing correlation matrix.
        Calculate absolute and then the average over this matrix.
        The Fingerprint can be obtained via `get_fourier_fingerprint`

        Args:
            fourier_fingerprint (jnp.ndarray): Correlation matrix of coefficients
        Returns:
            float: The FCC
        """
        # apply the mask on the fingerprint
        return jnp.nanmean(jnp.abs(fourier_fingerprint))

    @staticmethod
    def _per_axis_frequencies(
        freqs: Union[jnp.ndarray, List[jnp.ndarray]],
    ) -> List[np.ndarray]:
        """
        Normalize a frequency container into a list of per-axis frequency
        vectors. NumPy keeps these static labels static under jax.jit.

        Accepts a ragged list/tuple of per-axis vectors (the generic
        multi-feature case, where axis lengths differ), a 1-D vector
        (single input feature, also as a plain list of scalars), or a
        ``(n_input_feat, K)`` stack of equal length vectors.

        Args:
            freqs (Union[jnp.ndarray, List[jnp.ndarray]]): Frequency
                container as described above.

        Returns:
            List[np.ndarray]: One frequency vector per input feature.
        """
        if isinstance(freqs, (list, tuple)) and np.ndim(freqs[0]) > 0:
            # Ragged per-axis frequency vectors: a global np.asarray fails
            # on unequal axis lengths, so consume the per-axis list directly.
            # A plain list of scalars is a single axis and falls through.
            return [np.asarray(f) for f in freqs]
        fa = np.asarray(freqs)
        if fa.ndim == 1:
            return [fa]
        return [fa[i] for i in range(fa.shape[0])]

    @classmethod
    def _calculate_mask(
        cls, freqs: Union[jnp.ndarray, List[jnp.ndarray]]
    ) -> np.ndarray:
        """
        Determine the flat indices of the Fourier correlation matrix
        that lie on a non-negative-frequency row/column. Together with
        the strict-lower-triangle condition (handled by the caller),
        these indices select the entries of the correlation matrix
        that survive the redundancy filter applied in
        `get_fourier_fingerprint`:

        - rows/columns whose flat frequency component is negative are
          discarded (they are the complex-conjugate redundancies of
          their positive counterparts);
        - of the remaining positive-frequency sub-block, only the
          strict lower triangle is kept (the upper triangle, including
          the diagonal, contains either duplicates from symmetry or
          self-correlations).

        Args:
            freqs (Union[jnp.ndarray, List[jnp.ndarray]]): Frequencies.
                Either a 1-D vector (single input feature), a
                ``(n_input_feat, K)`` stack or a ragged list whose rows are
                the per-axis frequency vectors (multi-dim input).

        Returns:
            np.ndarray: 1-D int array of flat indices selecting the
                non-negative-frequency rows/cols of the fingerprint.
        """
        axes = cls._per_axis_frequencies(freqs)

        if len(axes) == 1:
            pos_flat = axes[0] >= 0
        else:
            # Multi-axis case: build the per-axis non-negativity masks and
            # combine them via meshgrid (no float `jnp.outer`!), then
            # flatten row-major to match the C-order flattening used by
            # the coefficient/correlation pipeline.
            grids = np.meshgrid(*[axis >= 0 for axis in axes], indexing="ij")
            nd_pos = reduce(np.logical_and, grids)
            pos_flat = nd_pos.flatten()

        return np.where(pos_flat)[0]

    @classmethod
    def _flat_frequencies(
        cls, freqs: Union[jnp.ndarray, List[jnp.ndarray]]
    ) -> np.ndarray:
        """
        Build the per-coefficient flat frequency labels in the same
        C-order used to flatten the coefficient/correlation pipeline, so
        they can be indexed by the flat indices from `_calculate_mask`.

        Args:
            freqs (Union[jnp.ndarray, List[jnp.ndarray]]): Either a 1-D
                vector (single input feature) or a ``(n_input_feat, K)``
                stack / ragged list of per-axis frequency vectors
                (multi-dim input).

        Returns:
            np.ndarray: 1-D frequency vector (single input feature) or a
                ``(N, n_input_feat)`` array of per-coefficient frequency
                tuples (multi-dim input).
        """
        axes = cls._per_axis_frequencies(freqs)
        if len(axes) == 1:
            return axes[0]
        # Multi-dim: per-axis vectors -> flat grid of frequency tuples in the
        # same C-order used by `_calculate_mask` and the coefficient reshape.
        grids = np.meshgrid(*axes, indexing="ij")
        return np.stack(grids, axis=-1).reshape(-1, len(axes))

    @classmethod
    def _calculate_coefficients(
        cls,
        model: Model,
        n_samples: int,
        random_key: Optional[random.PRNGKey] = None,
        scale: bool = False,
        **kwargs: Any,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Calculates the Fourier coefficients of a given model
        using `n_samples`.
        Optionally, `noise_params` can be passed to perform noisy simulation.

        Args:
            model (Model): The QFM model
            n_samples (int): Number of samples to calculate average of coefficients
            random_key (Optional[random.PRNGKey]): JAX random key for parameter
                initialization. If None, uses the model's internal random key.
            scale (bool, optional): Whether to scale the number of samples.
                Defaults to False.
            **kwargs: Additional keyword arguments for the model function.

        Returns:
            Tuple[jnp.ndarray, jnp.ndarray]: Parameters and Coefficients of size NxK
        """
        previous_params = model.params
        if n_samples > 0:
            if scale:
                total_samples = 2**model.n_qubits * n_samples * model.n_input_feat
                log.info(f"Using {total_samples} samples.")
            else:
                total_samples = n_samples
            model.initialize_params(random_key, repeat=total_samples)
        else:
            total_samples = 1

        coeffs, freqs = Coefficients.get_spectrum(
            model, shift=True, trim=True, **kwargs
        )

        params = model.params
        if isinstance(params, Tracer):
            # Do not leave a tracer on the model once jax.jit returns
            model.params = previous_params

        # Prune frequencies whose coefficients are capped to zero in every
        # sample, so they do not enter the correlation. A single frequency
        # axis drops them. A grid of several input features cannot drop
        # single points, and under jax.jit the shape must stay fixed, so they
        # are set to NaN instead, which the correlation treats as missing;
        # `_drop_pruned` removes them where the output allows.
        if kwargs.get("numerical_cap", -1) > 0:
            sample_axes = tuple(range(model.n_input_feat, coeffs.ndim))
            surviving = jnp.any(coeffs != 0, axis=sample_axes)
            if model.n_input_feat == 1 and not isinstance(coeffs, Tracer):
                surviving = np.asarray(surviving)
                coeffs, freqs = coeffs[surviving], freqs[surviving]
            else:
                surviving = jnp.expand_dims(surviving, sample_axes)
                coeffs = jnp.where(surviving, coeffs, jnp.nan)

        return params, coeffs, freqs

    @classmethod
    def _correlate(cls, mat: jnp.ndarray, method: str = "pearson") -> jnp.ndarray:
        """
        Correlates two arrays using `method`.
        Currently, `pearson`, `complex_pearson`, `spearman`, and `covariance`
        are supported.

        Args:
            mat (jnp.ndarray): Array of shape (N, K)
            method (str, optional): Correlation method. Defaults to "pearson".

        Raises:
            ValueError: If the method is not supported.

        Returns:
            jnp.ndarray: Correlation matrix of `a` and `b`.
        """
        assert len(mat.shape) >= 2, "Input matrix must have at least 2 dimensions"

        # The first axis is the sample axis; any remaining axes are flattened
        # in C order. Callers pass coefficients already flattened in C order
        # (first input feature slowest), the order that `_calculate_mask`
        # and `_flat_frequencies` index into.
        if method == "pearson":
            result = cls._pearson(mat.reshape(mat.shape[0], -1))
            # result = cls._pearson(mat.reshape(mat.shape[-1], -1, order="F"))
        elif method == "complex_pearson":
            result = cls._complex_pearson(mat.reshape(mat.shape[0], -1))
        elif method == "spearman":
            result = cls._spearman(mat.reshape(mat.shape[0], -1))
            # result = cls._spearman(mat.reshape(mat.shape[-1], -1, order="F"))
        elif method == "covariance":
            result = cls._covariance(mat.reshape(mat.shape[0], -1))
        else:
            raise ValueError(
                f"Unknown correlation method: {method}. Must be 'pearson', \
                             'complex_pearson', 'spearman' or 'covariance'."
            )

        return result

    @classmethod
    def _covariance(cls, mat: jnp.ndarray, minp: Optional[int] = 1) -> jnp.ndarray:
        """
        Compute the Hermitian sample covariance between columns of `mat`,
        permitting missing values (NaN or ±Inf).

        For each pair (i, j) the covariance is computed over the rows that are
        finite in both columns, as
        sum(conj(x_i - mean_i) * (x_j - mean_j)) / (nobs - 1),
        so it computes `X.conj().T @ X`.
        Real input collapses to the ordinary real sample covariance; complex
        input yields a complex matrix whose magnitude and angle carry the
        covariance strength and relative phase.


        Args:
            mat : array_like, shape (N, K)
                Input data.
            minp : int, optional
                Minimum number of paired observations required to form a
                covariance. If the number of valid pairs for (i, j) is < minp,
                the result is NaN.

        Returns:
            cov : ndarray, shape (K, K)
                Sample covariance matrix.
        """
        mat = jnp.asarray(mat)
        real_dtype = jnp.asarray(mat.real).dtype

        mask = jnp.isfinite(mat)
        fmask = mask.astype(real_dtype)
        safe = jnp.where(mask, mat, 0.0)

        nobs = fmask.T @ fmask
        nobs_safe = jnp.where(nobs > 0, nobs, 1.0)

        sum_x = safe.T @ fmask
        sum_y = fmask.T @ safe

        masked = safe * fmask
        sum_conj_xy = jnp.conj(masked).T @ masked

        sxy = sum_conj_xy - (jnp.conj(sum_x) * sum_y) / nobs_safe

        denom = jnp.where(nobs > 1, nobs - 1, jnp.nan)
        result = sxy / denom

        result = jnp.where(nobs < minp, jnp.nan, result)

        return result

    @classmethod
    def _complex_pearson(cls, mat: jnp.ndarray, minp: Optional[int] = 1) -> jnp.ndarray:
        """
        Compute the complex Pearson correlation between columns of `mat`,
        permitting missing values (NaN or ±Inf).

        This uses the Hermitian normalized covariance
        sum(conj(x_i - mean_i) * (x_j - mean_j)) /
        sqrt(sum(abs(x_i - mean_i)**2) * sum(abs(x_j - mean_j)**2)).
        Consequently, if column j is exp(1j * phi) times column i, then
        abs(corr[i, j]) is 1 and angle(corr[i, j]) is phi.

        Args:
            mat : array_like, shape (N, K)
                Input data.
            minp : int, optional
                Minimum number of paired observations required to form a correlation.
                If the number of valid pairs for (i, j) is < minp, the result is NaN.

        Returns:
            corr : ndarray, shape (K, K)
                Complex Pearson correlation matrix.
        """
        mat = jnp.asarray(mat)
        real_dtype = jnp.asarray(mat.real).dtype

        mask = jnp.isfinite(mat)
        fmask = mask.astype(real_dtype)
        safe = jnp.where(mask, mat, 0.0)

        nobs = fmask.T @ fmask
        nobs_safe = jnp.where(nobs > 0, nobs, 1.0)

        sum_x = safe.T @ fmask
        sum_y = fmask.T @ safe

        masked = safe * fmask
        sum_conj_xy = jnp.conj(masked).T @ masked

        safe_abs_sq = jnp.abs(safe) ** 2
        sum_abs_x2 = safe_abs_sq.T @ fmask
        sum_abs_y2 = fmask.T @ safe_abs_sq

        ssx = sum_abs_x2 - jnp.abs(sum_x) ** 2 / nobs_safe
        ssy = sum_abs_y2 - jnp.abs(sum_y) ** 2 / nobs_safe
        sxy = sum_conj_xy - (jnp.conj(sum_x) * sum_y) / nobs_safe

        denom = jnp.sqrt(ssx * ssy)
        result = jnp.where(denom > 0, sxy / denom, jnp.nan)
        magnitude = jnp.abs(result)
        result = jnp.where(magnitude > 1.0, result / magnitude, result)

        result = jnp.where(nobs < minp, jnp.nan, result)

        return result

    @classmethod
    def _pearson(cls, mat: jnp.ndarray, minp: Optional[int] = 1) -> jnp.ndarray:
        """
        Compute Pearson correlation between columns of `mat`,
        permitting missing values (NaN or ±Inf).

        The Pearson correlation is the normalized covariance,
        corr[i, j] = cov[i, j] / sqrt(cov[i, i] * cov[j, j]),
        so it is obtained by normalizing `_covariance` by the per-column
        standard deviations.

        If the input is complex, real and imaginary parts are stacked along
        the sample axis so that both components contribute to the correlation
        without discarding information.

        Args:
            mat : array_like, shape (N, K)
                Input data.
            minp : int, optional
                Minimum number of paired observations required to form a correlation.
                If the number of valid pairs for (i, j) is < minp, the result is NaN.

        Returns:
            corr : ndarray, shape (K, K)
                Pearson correlation matrix.
        """
        # Preserve complex information by splitting into real / imag samples.
        # After stacking the data is real, so the Hermitian `_covariance`
        # reduces to the ordinary real sample covariance.
        if jnp.iscomplexobj(mat):
            mat = jnp.concatenate([mat.real, mat.imag], axis=0)

        cov = cls._covariance(mat, minp=minp)

        # corr[i, j] = cov[i, j] / (std_i * std_j) with std_i = sqrt(cov[i, i])
        std = jnp.sqrt(jnp.diagonal(cov))
        denom = std[:, None] * std[None, :]
        result = jnp.where(denom > 0, cov / denom, jnp.nan)

        # clip numerical drift to [-1, 1]
        result = jnp.clip(jnp.real(result), -1.0, 1.0)

        return result

    @classmethod
    def _spearman(cls, mat: jnp.ndarray, minp: Optional[int] = 1) -> jnp.ndarray:
        """
        Based on Pandas correlation method as implemented here:
        https://github.com/pandas-dev/pandas/blob/main/pandas/_libs/algos.pyx

        Compute Spearman correlation between columns of `mat`,
        permitting missing values (NaN or ±Inf).

        If the input is complex, real and imaginary parts are stacked along
        the sample axis so that both components contribute to the correlation
        without discarding information.

        Args:
            mat : array_like, shape (N, K)
                Input data.
            minp : int, optional
                Minimum number of paired observations required to form a correlation.
                If the number of valid pairs for (i, j) is < minp, the result is NaN.

        Returns:
            corr : ndarray, shape (K, K)
                Spearman correlation matrix.
        """
        # Preserve complex information by splitting into real / imag samples
        if jnp.iscomplexobj(mat):
            mat = jnp.concatenate([mat.real, mat.imag], axis=0)

        mat = jnp.asarray(mat)
        N, K = mat.shape

        # trivial all-NaN answer if too few rows
        if N < minp:
            return jnp.full((K, K), jnp.nan)

        # mask of finite entries
        mask = jnp.isfinite(mat)  # shape (N, K), dtype=bool

        # rank column-wise ignoring NaNs: invalid entries are ranked last as
        # +inf, which leaves the ranks of the valid entries unchanged
        ranks = rankdata(jnp.where(mask, mat, jnp.inf), method="average", axis=0)
        ranks = jnp.where(mask, ranks, jnp.nan)

        # Vectorised Pearson on the ranks
        # Replace NaN ranks with 0; use mask to track validity.
        rank_mask = jnp.isfinite(ranks)
        safe_ranks = jnp.where(rank_mask, ranks, 0.0)

        # Pairwise valid-observation counts  (K, K)
        fmask = rank_mask.astype(ranks.dtype)
        nobs = fmask.T @ fmask

        # Pairwise sums over mutually-valid rows
        sum_x = safe_ranks.T @ fmask  # (K, K)
        sum_y = fmask.T @ safe_ranks  # (K, K)

        # Pairwise products
        masked_ranks = safe_ranks * fmask  # same as safe_ranks
        sum_xy = masked_ranks.T @ masked_ranks  # (K, K)

        safe_sq = safe_ranks**2
        sum_x2 = safe_sq.T @ fmask  # (K, K)
        sum_y2 = fmask.T @ safe_sq  # (K, K)

        nobs_safe = jnp.where(nobs > 0, nobs, 1.0)
        ssx = sum_x2 - sum_x**2 / nobs_safe
        ssy = sum_y2 - sum_y**2 / nobs_safe
        sxy = sum_xy - (sum_x * sum_y) / nobs_safe

        denom = jnp.sqrt(ssx * ssy)
        result = jnp.where(denom > 0, sxy / denom, jnp.nan)
        result = jnp.clip(result, -1.0, 1.0)

        # Enforce minp
        result = jnp.where(nobs < minp, jnp.nan, result)

        return result

    @classmethod
    def _weighting_linear(cls, fourier_fingerprint: jnp.ndarray) -> jnp.ndarray:
        """
        Performs weighting on the given correlation matrix.
        Here, low-frequent coefficients are weighted more heavily.

        Args:
            fourier_fingerprint (jnp.ndarray): Correlation matrix
        """
        assert (
            fourier_fingerprint.shape[0] % 2 != 0
            and fourier_fingerprint.shape[1] % 2 != 0
        ), (
            "Correlation matrix must have odd dimensions. \
            Hint: use `trim` argument when calling `get_spectrum`."
        )
        assert fourier_fingerprint.shape[0] == fourier_fingerprint.shape[1], (
            "Correlation matrix must be square."
        )

        # The weight matrix produced by the previous quadrant-mirror
        # construction has a closed form: it is a "tent" sum along the
        # two axes. Concretely, with N = fourier_fingerprint.shape[0]
        # (odd) and center = N // 2,
        #     W[i, j] = u[i] + u[j]
        # where u[k] = (center - |k - center|) / (2 * center)
        # is a triangular weighting peaking at the centre (the zero
        # frequency) and decaying linearly to 0 at the spectrum edges.
        N = fourier_fingerprint.shape[0]
        center = N // 2
        k = jnp.arange(N)
        u = (center - jnp.abs(k - center)) / (2 * center)

        return fourier_fingerprint * (u[:, None] + u[None, :])

    @classmethod
    def _weighting_mean(
        cls, fourier_fingerprint: jnp.ndarray, coeffs: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Performs weighting on the given correlation matrix.
        Here, we use the product of the mean of the coefficients as weights.
        This suppresses correlations where the mean of the coefficients is near zero.

        Args:
            fourier_fingerprint (jnp.ndarray): Correlation matrix
            coeffs (jnp.ndarray): Fourier coefficients
        """
        assert fourier_fingerprint.shape[0] == fourier_fingerprint.shape[1], (
            "Correlation matrix must be square."
        )
        assert len(coeffs.shape) >= 2, (
            "Coefficient matrix must contain coefficient axes and a sample axis."
        )

        coefficient_means = jnp.abs(jnp.mean(coeffs, axis=-1))
        # C order, matching the flattening of the correlated coefficients
        coefficient_means = coefficient_means.reshape(-1)

        assert fourier_fingerprint.shape[0] == coefficient_means.shape[0], (
            "Correlation matrix size must match the number of Fourier coefficients."
        )

        # Apply the rank-1 weight w[i] * w[j] via broadcasting instead
        # of materialising an explicit `jnp.outer` N x N intermediate.
        return (
            fourier_fingerprint
            * coefficient_means[:, None]
            * coefficient_means[None, :]
        )


class Datasets:
    @classmethod
    def generate_fourier_series(
        cls,
        random_key: random.PRNGKey,
        model: Model,
        coefficients_min: float = 0.0,
        coefficients_max: float = 1.0,
        zero_centered: bool = False,
    ) -> jnp.ndarray:
        """
        Generates the Fourier series representation of a function.
        It uses the `model.frequencies` property to retrieve the frequency
        information. This ensures that the resulting Fourier series is
        compatible with the model.

        This function is capable of generating $D$-dimensional Fourier series
        (again defined by `model.n_input_feat`).
        The highest frequency $N$ is retrieved per dimension.

        Samples of the Fourier coefficients are drawn from a uniform circle.

        Args:
            random_key (random.PRNGKey): Random number key for JAX.
            model (Model): The quantum circuit model.
            coefficients_min (float, optional): Minimum value for the coefficients.
                Defaults to 0.0.
            coefficients_max (float, optional): Maximum value for the coefficients.
                Defaults to 1.0.
            zero_centered (bool, optional): Whether to zero-center the coefficients.
                Defaults to False.

        Returns:
            jnp.ndarray: Input domain samples with shape ((N,)*D, D)
            jnp.ndarray: Fourier series values with shape ((N,)*D)
            jnp.ndarray: Fourier coefficients with shape ((N,)*D)

        """
        # TODO: the following code can be considered to
        # capturing a truly random spectrum.
        # add some constraints on the spectrum, i.e. not fully

        # Note: one key observation for understanding the following code is,
        # that instead of wrapping your head around symmetries in multi-
        # dimensional coefficient matrices, one can simply look at the flattened
        # version of such a matrix and reshape later. It just works out.
        domain_samples_per_input_dim = cls.construct_domain_samples(model)

        frequencies = cls.construct_frequencies(model)

        coefficients = cls.construct_coefficients(
            random_key, model, coefficients_min, coefficients_max, zero_centered
        )

        values = cls.calculate_values(
            domain_samples_per_input_dim, frequencies, coefficients
        )

        # return all the information we have
        return [
            domain_samples_per_input_dim.reshape(*model.degree, -1),
            values.reshape(model.degree),
            coefficients.reshape(model.degree),
        ]

    @classmethod
    def construct_domain_samples(
        cls, model: Model, mts: int = 1, mfs: int = 1
    ) -> jnp.ndarray:
        """
        Builds the input-domain sample grid for the model spectrum.

        Going from $[0, 2 \\pi \\, \\mathrm{mts}]$ with the resolution required
        for the highest frequency, permuted with the input dimensionality to get
        an n-d grid of domain samples (a "coordinate system").

        The grid follows the same convention as
        `Coefficients._fourier_transform`, so a dataset built here lands on the
        bins that `Coefficients.get_spectrum` analyses with the same `mts` and
        `mfs`. A target component at $k + j/r$ has period $2 \\pi r$, hence
        `mts` should be at least $r$ to cover a full period.

        Args:
            model (Model): The quantum circuit model.
            mts (int, optional): Domain oversampling, i.e. the number of
                periods covered. Defaults to 1.
            mfs (int, optional): Frequency oversampling, i.e. the sample
                density per period. Defaults to 1.

        Returns:
            jnp.ndarray: Domain samples with shape
                (mts $\\cdot$ mfs $\\cdot$ $\\prod$ degree, n_input_feat).
        """
        return jnp.stack(
            jnp.meshgrid(
                *[
                    jnp.arange(mts * mfs * d) * (2 * jnp.pi / (mfs * d))
                    for d in model.degree
                ],
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, model.n_input_feat)

    @classmethod
    def construct_frequencies(
        cls,
        model: Model,
        random_key: Optional[random.PRNGKey] = None,
        offgrid_mode: str = "none",
        offgrid_prob: float = 0.0,
        offgrid_resolution: int = 2,
    ) -> jnp.ndarray:
        """
        Builds the frequency-index grid for the model spectrum.

        This has the same shape as the domain samples returned by
        `construct_domain_samples`.

        By default the grid is the model's own comb, so the dataset is exactly
        representable. The off-grid modes move a controllable fraction of the
        components off that comb.
        Offsets are always multiples of $1/r$ for the given resolution $r$.

        Args:
            model (Model): The quantum circuit model.
            random_key (Optional[random.PRNGKey]): Random number key for JAX.
                Required unless `offgrid_mode` is "none".
            offgrid_mode (str, optional): How to displace components off the
                model comb. "none" keeps the model comb. "index" perturbs each
                frequency independently, which spans arbitrary combs that are
                in general not exactly reachable. "generator" perturbs the
                per-gate generator frequencies and rebuilds the comb as their
                Minkowski sum, which stays exactly reachable by an encoding
                pulse configuration. Defaults to "none".
            offgrid_prob (float, optional): Probability that a single component
                ("index") or generator ("generator") is displaced. Defaults to
                0.0, which reproduces the model comb in every mode. Note that
                this is the fraction of components that end up off the comb
                only in "index" mode: a sum of displaced generators can land
                back on an integer, so "generator" mode displaces noticeably
                fewer components than asked for and saturates well below one.
            offgrid_resolution (int, optional): Denominator $r$ of the offset
                grid, i.e. offsets are drawn from $\\{\\pm j/r\\}$ with
                $j = 1 \\dots r-1$. Defaults to 2, giving half-integer offsets.

        Returns:
            jnp.ndarray: Frequency indices with shape
                ($\\prod$ degree, n_input_feat).
        """
        if offgrid_mode == "none":
            frequencies = model.frequencies
        else:
            if random_key is None:
                raise ValueError(f"offgrid_mode={offgrid_mode!r} requires a random_key")
            if offgrid_resolution < 2:
                raise ValueError(
                    f"offgrid_resolution must be at least 2, "
                    f"got {offgrid_resolution}. There is no non-integer offset "
                    "on a grid of resolution 1."
                )
            if offgrid_mode == "index":
                displace = cls._displace_indices
            elif offgrid_mode == "generator":
                displace = cls._displace_generators
            else:
                raise ValueError(
                    f"Unknown offgrid_mode: {offgrid_mode!r}. Use one of "
                    "'none', 'index', 'generator'."
                )

            frequencies = []
            for i in range(model.n_input_feat):
                random_key, sub_key = random.split(random_key)
                frequencies.append(
                    displace(model, i, sub_key, offgrid_prob, offgrid_resolution)
                )

        return jnp.stack(jnp.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(
            -1, model.n_input_feat
        )

    @classmethod
    def _offsets(
        cls,
        random_key: random.PRNGKey,
        shape: Tuple[int, ...],
        prob: float,
        resolution: int,
    ) -> jnp.ndarray:
        """
        Draws signed offsets on the $1/r$ grid, zero where not displaced.

        Args:
            random_key (random.PRNGKey): Random number key for JAX.
            shape (Tuple[int, ...]): Shape of the offset array.
            prob (float): Probability that an entry is displaced.
            resolution (int): Denominator $r$ of the offset grid.

        Returns:
            jnp.ndarray: Offsets drawn from $\\{0\\} \\cup \\{\\pm j/r\\}$ with
                $j = 1 \\dots r-1$.
        """
        move_key, magnitude_key, sign_key = random.split(random_key, 3)
        magnitude = random.randint(magnitude_key, shape, 1, resolution) / resolution
        return (
            random.bernoulli(move_key, prob, shape)
            * random.rademacher(sign_key, shape)
            * magnitude
        )

    @classmethod
    def _displace_indices(
        cls,
        model: Model,
        feature: int,
        random_key: random.PRNGKey,
        prob: float,
        resolution: int,
    ) -> jnp.ndarray:
        """
        Displaces individual frequencies of one input feature off the comb.

        Each positive frequency is displaced independently, the result is
        re-sorted and mirrored so that the comb stays antisymmetric. This is
        what `construct_coefficients` relies on to enforce conjugate symmetry,
        and in turn what keeps the series real-valued. The comb never leaves
        the model's frequency range: an offset that would push a component past
        the highest frequency has its sign flipped rather than being clipped,
        which would put the component back on the comb.

        Args:
            model (Model): The quantum circuit model.
            feature (int): Index of the input feature.
            random_key (random.PRNGKey): Random number key for JAX.
            prob (float): Probability that a component is displaced.
            resolution (int): Denominator $r$ of the offset grid.

        Returns:
            jnp.ndarray: Displaced comb, same size as the model comb.
        """
        nominal = jnp.asarray(model.frequencies[feature])
        positive = nominal[nominal > 0]
        limit = positive[-1]

        offsets = cls._offsets(random_key, positive.shape, prob, resolution)
        # the smallest positive frequency is 1 and offsets are below 1, so only
        # the upper end of the range can be overshot
        offsets = jnp.where(positive + offsets > limit, -offsets, offsets)

        # ponytail: two components can collide (1 + 0.5 and 2 - 0.5), in which
        # case their coefficients simply add. Deduplicating would change the
        # number of components, which is the one thing the study holds fixed.
        positive = jnp.sort(positive + offsets)

        return jnp.concatenate([-jnp.flip(positive), jnp.zeros(1), positive])

    @classmethod
    def _displace_generators(
        cls,
        model: Model,
        feature: int,
        random_key: random.PRNGKey,
        prob: float,
        resolution: int,
    ) -> jnp.ndarray:
        """
        Displaces the generator frequencies of one input feature off the comb.

        Mirrors `Encoding.get_spectrum`, but scales each encoding gate's
        generator by a displaced $\\eta$ before taking the Minkowski sum, which
        is exactly what an encoding pulse scaler does to the gate it drives.
        The reachable comb then grows past the model degree in both count and
        range, so each model frequency claims the closest reachable one that is
        still inside the model's range. Staying in range matters: a component
        beyond the highest model frequency would be unreachable.
        Two model frequencies may end up claiming the same
        reachable one, as in `_displace_indices`.

        Args:
            model (Model): The quantum circuit model.
            feature (int): Index of the input feature.
            random_key (random.PRNGKey): Random number key for JAX.
            prob (float): Probability that a generator is displaced.
            resolution (int): Denominator $r$ of the offset grid.

        Returns:
            jnp.ndarray: Displaced comb, same size as the model comb.
        """
        # the offset draw and in-range flip live in _generator_etas, so the
        # scalers exposed by generator_etas cannot desync from this comb
        eta = cls._generator_etas(model, feature, random_key, prob, resolution)

        base = {"hamming": 1, "binary": 2, "ternary": 3}[model._enc._strategy]
        nominal = np.asarray(model.frequencies[feature])
        limit = nominal.max()
        mask = np.asarray(model.data_reupload[..., feature], dtype=bool)
        scale = base ** np.arange(mask.shape[1])

        # Minkowski sum over the displaced per-gate generators. Rounded before
        # deduplication, which is exact for a power-of-two resolution.
        reach = {0.0}
        for layer, qubit in zip(*np.nonzero(mask)):
            generator = scale[qubit] * eta[layer, qubit]
            reach = {
                round(a + s * generator, 9) for a in reach for s in (-1.0, 0.0, 1.0)
            }
        reachable = sorted(v for v in reach if 0 < v <= limit)

        # claim the closest reachable frequency, so the displaced comb tracks
        # the original one
        positive = jnp.sort(
            jnp.asarray(
                [
                    min(reachable, key=lambda v: abs(v - frequency))
                    for frequency in nominal[nominal > 0]
                ],
                dtype=float,
            )
        )

        return jnp.concatenate([-jnp.flip(positive), jnp.zeros(1), positive])

    @classmethod
    def _generator_etas(
        cls,
        model: Model,
        feature: int,
        random_key: random.PRNGKey,
        prob: float,
        resolution: int,
    ) -> np.ndarray:
        """
        The per-gate scalers $\\eta = 1 + \\text{offset}$ applied to the
        encoding generators of one input feature in `offgrid_mode='generator'`.

        This is the offset draw and in-range flip shared with
        `_displace_generators`; the returned array has the shape of the
        data-reupload mask ($n_\\text{layers}, n_\\text{qubits}$) and holds
        exactly the encoding pulse amplitude scalers that make the generator
        comb reachable.

        Args:
            model (Model): The quantum circuit model.
            feature (int): Index of the input feature.
            random_key (random.PRNGKey): Random number key for JAX.
            prob (float): Probability that a generator is displaced.
            resolution (int): Denominator $r$ of the offset grid.

        Returns:
            np.ndarray: Amplitude scalers $\\eta$, shape
                ($n_\\text{layers}, n_\\text{qubits}$).
        """
        base = {"hamming": 1, "binary": 2, "ternary": 3}.get(model._enc._strategy)
        if base is None:
            raise ValueError(
                f"offgrid_mode='generator' does not support the "
                f"{model._enc._strategy!r} encoding strategy, which has no "
                "per-gate pulse parametrization to displace."
            )

        nominal = np.asarray(model.frequencies[feature])
        limit = nominal.max()
        mask = np.asarray(model.data_reupload[..., feature], dtype=bool)
        scale = base ** np.arange(mask.shape[1])
        offsets = np.asarray(cls._offsets(random_key, mask.shape, prob, resolution))
        offsets = np.where(scale * (1.0 + offsets) > limit, -offsets, offsets)
        return 1.0 + offsets

    @classmethod
    def generator_etas(
        cls,
        model: Model,
        random_key: random.PRNGKey,
        offgrid_prob: float,
        offgrid_resolution: int,
    ) -> List[np.ndarray]:
        """
        The encoding pulse amplitude scalers `construct_frequencies` applies in
        `offgrid_mode='generator'`, one ($n_\\text{layers}, n_\\text{qubits}$)
        array per input feature.

        Call with the same `random_key` passed to `construct_frequencies` to
        recover the encoding pulse configuration that makes the off-grid target
        reachable, e.g. to oracle-initialize or score trained scalers against
        it. The per-feature key split mirrors `construct_frequencies`.

        Args:
            model (Model): The quantum circuit model.
            random_key (random.PRNGKey): The key passed to
                `construct_frequencies`.
            offgrid_prob (float): Probability that a generator is displaced.
            offgrid_resolution (int): Denominator $r$ of the offset grid.

        Returns:
            List[np.ndarray]: Amplitude scalers $\\eta$ per input feature.
        """
        etas = []
        for i in range(model.n_input_feat):
            random_key, sub_key = random.split(random_key)
            etas.append(
                cls._generator_etas(model, i, sub_key, offgrid_prob, offgrid_resolution)
            )
        return etas

    @classmethod
    def construct_coefficients(
        cls,
        random_key: random.PRNGKey,
        model: Model,
        coefficients_min: float = 0.0,
        coefficients_max: float = 1.0,
        zero_centered: bool = False,
    ) -> jnp.ndarray:
        """
        Samples the conjugate-symmetric Fourier coefficient vector.

        Coefficients are drawn from a uniform circle (see `uniform_circle`).
        The offset coefficient (first entry) is either zeroed or made real,
        then the spectrum is mirrored to enforce conjugate symmetry.

        Args:
            random_key (random.PRNGKey): Random number key for JAX.
            model (Model): The quantum circuit model.
            coefficients_min (float, optional): Minimum value for the
                coefficients. Defaults to 0.0.
            coefficients_max (float, optional): Maximum value for the
                coefficients. Defaults to 1.0.
            zero_centered (bool, optional): Whether to zero-center the
                coefficients. Defaults to False.

        Returns:
            jnp.ndarray: Conjugate-symmetric coefficient vector of size
                $\\prod$ degree.
        """
        coefficients = cls.uniform_circle(
            random_key,
            low=coefficients_min,
            high=coefficients_max,
            size=math.prod(model.degree) // 2 + 1,
        )

        # zero center (first coeff = 0)
        # we can assume the first coeff is the offset, because we're dealing
        # with a non-symmetric spectrum here
        if zero_centered:
            coefficients = coefficients.at[0].set(0.0)
        else:
            coefficients = coefficients.at[0].set(coefficients[0].real)

        # ensure symmetry (here, non_negative_ is removed!),
        # giving us the full coefficients vector
        return jnp.concat(
            [
                jnp.flip(coefficients[..., 1:]).conjugate(),
                coefficients,
            ],
            axis=-1,
        )

    @classmethod
    def calculate_values(
        cls,
        domain_samples: jnp.ndarray,
        frequencies: jnp.ndarray,
        coefficients: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Evaluates the real-valued Fourier series on the domain grid.

        Vectorized version of
        $f(x) = \\sum_{n=0}^{N-1} c_n e^{i \\omega_n x}$ that takes the input
        dimension into account, normalized by the number of coefficients.

        Args:
            domain_samples (jnp.ndarray): Domain samples with shape
                (n_points, n_input_feat).
            frequencies (jnp.ndarray): Frequency indices with shape
                (n_freqs, n_input_feat).
            coefficients (jnp.ndarray): Fourier coefficients with shape
                (n_freqs,).

        Returns:
            jnp.ndarray: Real-valued Fourier series samples with shape
                (n_points,).
        """
        return jnp.real(
            (jnp.exp(1j * (domain_samples @ frequencies.T)) * coefficients).sum(axis=1)
            / coefficients.size
        )

    @classmethod
    def uniform_circle(
        cls,
        random_key: random.PRNGKey,
        size: Union[jnp.ndarray, List, int],
        low=0.0,
        high=1.0,
    ):
        """
        Random number generator for complex numbers sampled inside the unit circle

        Args:
            random_key (random.PRNGKey): Random number key for JAX.
            size (Union[jnp.ndarray, int]): Number of samples. If a 2D array is passed,
                the first dimension will be the number of dimensions.
            low (float, optional): Minimum Radius. Defaults to 0.0.
            high (float, optional): Maximum Radius. Defaults to 1.0.

        Returns
            jnp.ndarray: Array of complex numbers with shape of `size`
        """

        if isinstance(size, int):
            size = jnp.array([size])

        random_key, random_key1 = random.split(random_key)
        return jnp.sqrt(
            random.uniform(random_key, size, minval=low, maxval=high)
        ) * jnp.exp(2j * jnp.pi * random.uniform(random_key1, size))
