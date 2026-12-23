"""test_validation.py - Geometric and physical validation tests.

Validates the rotation convention that the detection geometry assumes.
Run with: pytest tests/test_validation.py -v
"""

import jax.numpy as jnp
from hwoutils.transforms import resample_flux


class TestRotationDirection:
    """Verify rotation follows coronagraphoto convention."""

    def test_rotation_matches_coronagraphoto(self):
        """Positive rotation should match coronagraphoto's behavior.

        With origin="lower", positive rotation_deg rotates the image content
        counterclockwise. This matches coronagraphoto exactly.
        """
        # Create image with a dot on the right (west, +column).
        img = jnp.zeros((33, 33))
        img = img.at[16, 26].set(1.0)  # Center at (16,16), dot at x=+10

        # Apply rotation - should match coronagraphoto
        rotated = resample_flux(img, 1.0, 1.0, (33, 33), rotation_deg=90.0)

        # With origin="lower", +90 deg moves right (west) to up (north).
        peak = jnp.unravel_index(jnp.argmax(rotated), rotated.shape)
        # Peak should be at row=26 (north), column=16 (center).
        assert peak == (26, 16), f"Expected (26,16), got {peak}"
