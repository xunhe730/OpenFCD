# Method

OpenFCD compares each frame with a reference image of the same checkerboard
recorded through a flat surface. Refraction at the curved surface shifts the
pattern; the shift gives the surface slope, and integrating the slope gives the
height.

## From images to height

1. **Illumination.** Frame and reference are divided by a smooth background to
   remove uneven lighting.
2. **Carriers.** The checkerboard produces two perpendicular peaks in the
   Fourier transform of the reference, the carriers **k**₁ and **k**₂. For square
   cells of side $p$, $|\mathbf{k}| = \pi\sqrt{2}/p$, which also sets the image
   scale in pixels per millimetre.
3. **Scale matching.** If the pattern scale differs by more than 0.5% between
   frame and reference, the reference is rescaled.
4. **Opaque bodies.** Masked pixels are filled with a pattern synthesized from
   the carriers, so that they do not disturb the Fourier transform. They are
   `NaN` in the result.
5. **Demodulation.** Each frame is filtered around the carriers. The phase
   change of the two carriers gives the displacement field
   $\mathbf{u} = (u, v)$ in pixels.
6. **Integration.** The height follows from integrating the displacement in the
   Fourier domain, followed by the conversion to millimetres below.
7. **Post-processing.** A plane is subtracted, because a uniform shift between
   frame and reference is indistinguishable from a tilted surface. A margin at
   the image border is set to `NaN`. A high-pass filter is available and off by
   default.

## Calibration

For small slopes and a distant camera, the displacement in the pattern plane is

$$
\mathbf{u} = -\alpha\, h_\mathrm{eff}\, \nabla\eta,
\qquad \alpha = 1 - \frac{n_\mathrm{air}}{n},
$$

where $n$ is the refractive index of the liquid. The sign depends on the
direction chosen for the displacement. For a stack of layers between the pattern
and the surface, each of thickness $d_i$ and index $n_i$,

$$
h_\mathrm{eff} = \sum_i d_i\, \frac{n}{n_i}
$$

(Moisy et al. 2009). A layer denser than the liquid bends the ray towards the
normal and counts for less than its thickness: 4 mm of acrylic ($n_i = 1.49$)
under 10 mm of water ($n = 1.333$) gives $h_\mathrm{eff} = 13.58$ mm.

The integration works in pixels both for the displacement and for the position,
so the image scale $s$ (px/mm) enters squared:

$$
\eta = \frac{\eta_\mathrm{px}}{\alpha\, h_\mathrm{eff}\, s^2}.
$$

Because $s$ is obtained from the pattern, $\eta \propto p^2$: the measured height
is twice as sensitive to the cell size as a measured length.

In `project.yaml`, the cell side $p$ is stored as `geometry.pattern_period_mm`.
The name is historical; the value is the side of one cell, not the length of a
black and white pair.

## Limits

- **Steep slopes.** The phase is determined up to $2\pi$. A displacement larger
  than half a carrier wavelength cannot be recovered. Frames that approach this
  limit are flagged by the quality control.
- **Mean height.** Only slopes are measured. The absolute level and a uniform
  tilt of the surface are not available.
- **Image border.** The Fourier integration assumes a periodic field, which
  distorts the height near the border. Keep the area of interest away from it;
  the margin set to `NaN` removes only the outermost part.
- **Edges of masked bodies.** The filled pattern carries no information, so
  values next to a mask are less reliable. The mask margin is adjustable.
- **Reference.** A reference recorded with another camera position, water depth
  or illumination introduces a slowly varying bias. A high-pass filter can hide
  this bias but does not correct it.

## Quality control

Each frame stores the maps used to judge it: carrier amplitude, phase residual,
the mismatch between the measured slope and the slope of the integrated height,
and the curl of the slope field, which vanishes for a perfect measurement.

The verdict of a frame summarizes these maps over the whole field. `WARN` and
`FAIL` ask you to look at the maps; `qc_reasons` names the criterion. A mismatch
that is confined to the image border, which is common when the field of view holds
only a few wavelengths, does not affect the interior. The thresholds are set
under `qc` in `project.yaml`. Adjust them with a flat-surface recording from your
own setup (`openfcd noise-floor`).

## References

- S. Wildeman, *Experiments in Fluids* **59**, 97 (2018).
  [doi:10.1007/s00348-018-2553-9](https://doi.org/10.1007/s00348-018-2553-9)
- F. Moisy, M. Rabaud, K. Salsac, *Experiments in Fluids* **46**, 1021–1036 (2009).
  [doi:10.1007/s00348-008-0608-z](https://doi.org/10.1007/s00348-008-0608-z)
