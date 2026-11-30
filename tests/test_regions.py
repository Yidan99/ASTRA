"""GPU regression tests for contour regions and future-frame attention."""

import copy
import unittest

import torch


@unittest.skipUnless(
    torch.cuda.is_available(), "Region operations require CUDA and CuPy"
)
class RegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import networks.MVT_network as region

        cls.region = region
        torch.manual_seed(2020)

    def test_boundary_correspondence_uses_valid_coordinates(self):
        from tests.reference_attention import matching_reference

        mask = torch.arange(81, device="cuda", dtype=torch.float32).reshape(1, 1, 9, 9)
        target = torch.ones(1, 4, 9, 9, device="cuda")
        for future in [target, -target, torch.zeros_like(target)]:
            actual = self.region.related_mask_generator_no_pose(
                mask, target, future, scale=1
            )
            self.assertTrue(
                torch.equal(actual, matching_reference(mask, target, future))
            )

    def test_contour_refinement_and_label_permutation(self):
        mask = torch.ones(1, 1, 32, 32, device="cuda")
        contour = (torch.arange(32, device="cuda")[None, :] // 8).expand(32, 32)
        parts, _ = self.region.refined_decomposition(
            mask, contour, num_submasks=2, threshold=0.4
        )
        permuted, _ = self.region.refined_decomposition(
            mask, 100 - 7 * contour, num_submasks=2, threshold=0.4
        )
        constant, _ = self.region.refined_decomposition(
            mask, torch.zeros_like(contour), num_submasks=2, threshold=0.4
        )
        self.assertTrue(torch.equal(parts, permuted))
        self.assertFalse(torch.equal(parts, constant))
        self.assertTrue((parts.sum(1) <= 1).all())
        self.assertTrue((parts.sum((2, 3)) > 0).all())

    def test_merge_preserves_accumulated_pixels(self):
        masks = []
        for x in range(3):
            m = torch.zeros(20, 20, device="cuda")
            m[10, x + 8] = 1
            masks.append(m)
        result = self.region.merge_small_masks(masks, 400)
        self.assertTrue(
            torch.equal(torch.stack(result).amax(0), torch.stack(masks).amax(0))
        )

    def test_attention_forward_backward_matches_independent_reference(self):
        from tests.reference_attention import dense_reference

        for mode in ["none", "abs", "cpb"]:
            for tiled in [False, True]:
                with self.subTest(mode=mode, tiled=tiled):
                    model = self.region.RAttention(
                        8,
                        num_heads=2,
                        pos_mode=mode,
                        q_chunk_size=3,
                        k_chunk_size=4,
                        sdpa_eager_threshold=0 if tiled else 10**9,
                    ).cuda()
                    model.q_inner = 3
                    model.k_inner = 4
                    reference = copy.deepcopy(model)
                    x = torch.randn(3, 8, 5, 7, device="cuda", requires_grad=True)
                    z = torch.randn_like(x, requires_grad=True)
                    xr = x.detach().clone().requires_grad_()
                    zr = z.detach().clone().requires_grad_()
                    tm = (torch.rand(3, 1, 5, 7, device="cuda") > 0.45).float()
                    sm = (torch.rand_like(tm) > 0.55).float()
                    sm[-1].zero_()
                    actual = model(x, z, tm, sm)
                    expected = dense_reference(reference, xr, zr, tm, sm)
                    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
                    weight = torch.randn_like(actual)
                    left = torch.autograd.grad(
                        (actual * weight).sum(),
                        [x, z] + list(model.parameters()),
                        allow_unused=True,
                    )
                    right = torch.autograd.grad(
                        (expected * weight).sum(),
                        [xr, zr] + list(reference.parameters()),
                        allow_unused=True,
                    )
                    for a, b in zip(left, right):
                        if a is None and b is None:
                            continue
                        if a is None:
                            a = torch.zeros_like(b)
                        if b is None:
                            b = torch.zeros_like(a)
                        torch.testing.assert_close(a, b, rtol=3e-4, atol=3e-5)


if __name__ == "__main__":
    unittest.main()
