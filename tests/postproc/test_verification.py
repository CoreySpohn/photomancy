"""test_verification.py - Numerical, Geometric, and Physical Verification.

Validates:
1. Numerical accuracy of Snapshot PCA (vs Standard SVD).
2. End-to-end signal preservation and differentiability.

Run with: pytest tests/test_verification.py -v
"""

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.transforms import shift_image

from photomancy.postproc.core.pca import get_pca_basis, pca_subtract


class TestPCANumericalAccuracy:
    """Verify the custom Snapshot PCA implementation matches standard Linear Algebra."""

    def test_snapshot_matches_numpy_svd(self):
        """The computed basis should match standard SVD basis vectors (NumPy).

        This is critical verification: it proves your optimized 'Snapshot Method'
        yields the exact same mathematical result as the slow, standard O(N^3) SVD.
        """
        # Create random reference cube (N_frames < N_pixels)
        n_frames, ny, nx = 20, 10, 10
        ref_cube_np = np.random.default_rng(0).standard_normal((n_frames, ny, nx))
        n_modes = 5

        # 1. Run the snapshot PCA (JAX)
        basis_jax, _ = get_pca_basis(jnp.array(ref_cube_np), n_modes)

        # 2. Run Standard SVD (NumPy) for ground truth
        # Flatten -> Center -> SVD
        flat_ref = ref_cube_np.reshape(n_frames, -1)
        flat_ref -= np.mean(flat_ref, axis=0)
        # SVD: X = U S Vt. Basis vectors are rows of Vt.
        _, _, vt = np.linalg.svd(flat_ref, full_matrices=False)
        basis_svd = vt[:n_modes]

        # 3. Compare Basis Vectors
        # Note: Eigenvectors are unique up to a sign flip (+v or -v are both valid).
        # We check that the absolute correlation is ~1.0.
        for i in range(n_modes):
            dot_prod = jnp.dot(basis_jax[i], basis_svd[i])
            assert jnp.abs(jnp.abs(dot_prod) - 1.0) < 1e-5, (
                f"Mode {i} mismatch. Correlation: {dot_prod}"
            )


class TestEndToEndPhysics:
    """Verify scientific fidelity (RDI Throughput) and Differentiability."""

    def test_rdi_signal_preservation(self):
        """Verify PCA preserves a planet absent from the reference library (RDI)."""
        ny, nx = 31, 31
        n_frames = 50

        # Reference Cube (Noise only, no planet)
        key = jax.random.PRNGKey(0)
        ref_cube = jax.random.normal(key, (n_frames, ny, nx))

        # Science Image (Planet + Noise)
        psf = jnp.exp(
            -((jnp.mgrid[:ny, :nx][0] - 15) ** 2 + (jnp.mgrid[:ny, :nx][1] - 15) ** 2)
            / 2.0
        )
        psf /= jnp.sum(psf)
        science_image = 100.0 * shift_image(psf, 0.0, 5.0, order=3)

        # PCA Subtraction
        basis, mean_ref = get_pca_basis(ref_cube, n_modes=5)
        residual = pca_subtract(science_image, basis, mean_ref)

        # Measure Flux in Residual (Aperture Photometry)
        # In RDI, the planet is orthogonal to the reference noise, so it is preserved.
        y, x = jnp.indices((ny, nx))
        dist = jnp.sqrt((y - 15.0) ** 2 + (x - 20.0) ** 2)
        aperture_flux = jnp.sum(residual * (dist < 2.0))

        # Should recover >75% of flux (some loss to chance correlations is normal)
        assert aperture_flux > 75.0

    def test_differentiability(self):
        """Verify gradients flow from Residuals back to the source parameters."""
        # This confirms the library is ready for HMC / Forward Modeling
        ref_cube = jax.random.normal(jax.random.PRNGKey(1), (5, 20, 20))
        basis, mean_ref = get_pca_basis(ref_cube, 2)
        psf = jnp.ones((20, 20))

        def loss_fn(flux, pos_y, pos_x):
            img = flux * shift_image(psf, pos_y - 9.5, pos_x - 9.5, order=3)
            res = pca_subtract(img, basis, mean_ref)
            return jnp.sum(res**2)

        # Calculate gradients
        grad_fn = jax.grad(loss_fn, argnums=(0, 1, 2))
        grads = grad_fn(10.0, 10.0, 10.0)

        # Gradients must be finite and non-zero
        assert all(jnp.isfinite(g) for g in grads)
        assert all(abs(g) > 0.0 for g in grads)
