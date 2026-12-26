# Spatial filters

Oceanostics provides spatial filters that operate directly on Oceananigans fields.
All filters are built on top of Oceananigans'
[`KernelFunctionOperation`](https://clima.github.io/OceananigansDocumentation/dev/appendix/library/#Oceananigans.AbstractOperations.KernelFunctionOperation),
so they compose with the rest of the Oceananigans ecosystem (outputs, reductions,
other operations, etc.) and run on both CPU and GPU.

## Box filter

The [`BoxFilter`](@ref) computes a local running-mean (box average) of a field
over one or more grid directions. The stencil size is controlled by the `N`
keyword: each filtered direction uses an `N`-point symmetric average centred on
the current cell — i.e. `N` cells contribute to one filtered output value.
`N` must be an **odd integer ≥ 3**, and refers to the size of the *filter
stencil*, not the grid.

Multi-direction filters are fused into a single kernel at compile time, so
a 3D box filter performs one pass over the data, not three.

### Basic usage

Build a reusable filter once with the keyword-only constructor, then apply it to any field by calling
it — `bf(ψ)` returns a `KernelFunctionOperation` that you wrap in a `Field`:

```jldoctest filters
julia> using Oceananigans, Oceanostics

julia> grid = RectilinearGrid(size=(32, 32), x=(0, 1), z=(0, 1),
                              topology=(Periodic, Flat, Bounded));

julia> c = CenterField(grid);

julia> set!(c, (x, z) -> sin(2π * x) * z);

julia> bf = BoxFilter(; dims=(1, 3), N=5)
BoxFilter(dims=(1, 3), N=5, boundary=:shrink)

julia> c̄ = Field(bf(c));

julia> size(c̄)
(32, 1, 32)
```

The same `bf` can be applied to as many fields as you like. A one-step shortcut
`BoxFilter(ψ; dims, N, boundary)`, which builds and applies the filter in a single call, is also
accepted throughout.

### Boundary handling

For `Periodic` directions, stencil offsets are always wrapped — the `boundary`
keyword is silently ignored. For `Bounded` directions the `boundary` keyword
selects how out-of-bounds offsets are treated:

| `boundary`            | Behaviour                                                        |
|:----------------------|:-----------------------------------------------------------------|
| `:shrink` *(default)* | Drop out-of-bounds offsets from sum **and** count (honest local average; stencil shrinks near walls). |
| `:edge`               | Replicate the nearest interior cell (`ψ[1]` or `ψ[N]`).          |
| `(left=a, right=b)`   | Pad with constant `a` on the low side and `b` on the high side.  |

A single spec applies to every filtered dimension, or a tuple gives per-dimension control:

```jldoctest filters
julia> bf_edge  = BoxFilter(; dims=(1, 3), N=3, boundary=:edge);

julia> bf_mixed = BoxFilter(; dims=(1, 3), N=3, boundary=(:shrink, (left=0.0, right=0.0)));

julia> size(Field(bf_edge(c))) == size(Field(bf_mixed(c))) == (32, 1, 32)
true
```

### API reference

```@docs
BoxFilter
```

## Gaussian filter

The [`GaussianFilter`](@ref) computes a Gaussian-weighted local average of a
field over one or more grid directions. Along a single filtered direction the
filtered value at cell ``i`` is

```math
\bar{\psi}_i = \frac{\sum_m \Delta_m \, e^{-(x_m - x_i)^2 / (2\sigma^2)} \, \psi_m}
                    {\sum_m \Delta_m \, e^{-(x_m - x_i)^2 / (2\sigma^2)}} ,
```

where ``m`` runs over the cells of the stencil centred on ``i``; ``x_m`` and
``\Delta_m`` are the coordinate and width of cell ``m`` along the filtered
direction, ``x_i`` is the current cell's coordinate, and ``\sigma`` is the
kernel's standard deviation in **physical units** (the same as the grid
spacing). In words: each cell's Gaussian weight
``e^{-(x_m - x_i)^2 / (2\sigma^2)}`` is multiplied by that cell's own width
``\Delta_m``, and the **same** ``\Delta_m``-weighted sum appears in the
normalizing denominator. The normalization returns a constant field unchanged
and keeps every boundary policy consistent, while the ``\Delta_m`` factor is the
quadrature weight (the ``dx'`` of ``\int G_\sigma(x-x')\,\psi(x')\,dx' \big/
\int G_\sigma(x-x')\,dx'``) that makes the discrete sum approximate the
continuous Gaussian convolution. Multi-direction filters apply this to each
filtered direction in turn.

`σ` is the only required parameter beyond `dims` — `N` is inferred
per-direction from `σ` and the minimum cell spacing in that direction so the
stencil extends at least `2σ` on each side of the current cell. To override,
pass `N` explicitly: a single odd integer (≥ 3) applies to every filtered
dim, or a tuple of odd integers sets one count per dim.

`dims` and `boundary` work identically to `BoxFilter`.

For a worked end-to-end example, see the
[Two-dimensional turbulence example](@ref two_d_turbulence_example), which filters a turbulent flow
at three widths, computes a subfilter tracer flux, and closes the budgets of the filtered and
subfilter kinetic energy.

### Variably spaced (stretched) grids

`GaussianFilter` works on stretched grids, but it is around 4 times slower than
on regular grids:

- Along a **uniformly spaced** direction every ``\Delta_m`` is equal, so it
  factors out of the sum and cancels between numerator and denominator. The
  weights then reduce to a plain ``e^{-(x_m - x_i)^2 / (2\sigma^2)}`` that is
  identical for every cell, so they are precomputed once and looked up — the
  fast path used on regular grids.
- Along a **variably spaced** direction ``x_m`` and ``\Delta_m`` differ from cell
  to cell, so the weights cannot be precomputed and are evaluated on the fly.
  Keeping the per-cell ``\Delta_m`` factor is what stops the average from being
  biased toward finely resolved regions; it makes the filter preserve constants
  exactly and linear fields to quadrature accuracy. Past a `Bounded` wall the
  stencil continues with cells as wide as the boundary cell, so `:edge` and
  constant padding weight each padded value by its distance from the current
  cell, as they do on a uniform direction.

Directions are handled independently, so a grid that is uniform in `x` and `y`
but stretched in `z` uses the fast path for the horizontal directions and the
node-distance path for the vertical:

```jldoctest filters
julia> stretched_grid = RectilinearGrid(size=(16, 16),
                                        x=(0, 1),
                                        z=k -> -1 + (k-1)/16 + 0.05sin(2π*(k-1)/16),
                                        topology=(Periodic, Flat, Bounded));

julia> cz = CenterField(stretched_grid); set!(cz, (x, z) -> sin(2π*x) * z);

julia> gf = GaussianFilter(; dims=(1, 3), σ=0.1)
GaussianFilter(dims=(1, 3), σ=0.1, N=nothing, boundary=:shrink)

julia> c̄z = Field(gf(cz));

julia> c̄z isa Field
true
```

Because the filter stores only its parameters (not a grid or field), the same `gf` applies to a field
on any grid — here the uniform grid from the box-filter example above:

```jldoctest filters
julia> c̄_gauss = Field(gf(c));

julia> c̄_gauss isa Field
true
```

Pass `N` to override the default stencil:

```jldoctest filters
julia> gf_wide   = GaussianFilter(; dims=(1,), σ=0.05, N=11);

julia> gf_perdim = GaussianFilter(; dims=(1, 3), σ=0.05, N=(7, 11));

julia> (Field(gf_wide(c)) isa Field, Field(gf_perdim(c)) isa Field)
(true, true)
```

### [Performance notes](@id filter_performance)

The staged (separable) evaluation only fires when the filter operation is the direct operand of a
`Field`. Composing it into another `AbstractOperation` hides it from that dispatch, and the filter
silently falls back to the fused, single-kernel path:

```julia
Field(gf(ψ))         # staged: d one-dimensional passes
Field(gf(ψ) - φ)     # fused:  one Nᵈ-point kernel
```

Both forms produce the same result, so the only symptom is speed. The penalty has two parts. First, the
read count per output cell grows from `d × N` to `Nᵈ`, and, more importantly, the filtered operand is
re-evaluated at every one of those `Nᵈ` stencil points instead of once per cell.

Second, filtering a stored `Field` is comparatively cheap either way, because reading
an array element is cheap. Filtering an expensive `KernelFunctionOperation` is not, because the
operation is recomputed from scratch at every stencil point.

A quick calculation of the subfilter scale dissipation `εₖˢ = filter(εₖ) - εₖˡ` illustrates this, since
[`KineticEnergyDissipationRate`](@ref Oceanostics.KineticEnergyEquation.DissipationRate) is a nine-term
viscous-flux contraction rather than a stored array. We build a small LES and filter it horizontally
with a width of `ℓ = 8Δx`, which is a 15-point stencil along each filtered direction:

```@example filters_perf
using Oceananigans, Oceanostics

grid  = RectilinearGrid(size=(32, 32, 32), extent = (1, 1, 1))
model = NonhydrostaticModel(grid; closure = SmagorinskyLilly())

Δx = minimum_xspacing(grid)
gf = GaussianFilter(; dims=(1, 2), σ = 8Δx / (2 * sqrt(2 * log(2))))

εₖ  = KineticEnergyDissipationRate(model)                  # an expensive KernelFunctionOperation
εₖˡ = FilteredKineticEnergyDissipationRate(model, gf)      # dissipation of the filtered flow
nothing # hide
```

`Oceanostics.SpatialFilters` is the staged path, `Oceananigans.AbstractOperations` the generic fused one.
Timing both, after a warm-up call so that compilation is not counted:

```@repl filters_perf
∫εₖˢ_fused  = ∫dV(      gf(εₖ)  - εₖˡ);
∫εₖˢ_staged = ∫dV(Field(gf(εₖ)) - εₖˡ);
compute!(∫εₖˢ_fused); compute!(∫εₖˢ_staged);   # warm up so compilation is not timed
t_fused  = @elapsed compute!(∫εₖˢ_fused)
t_staged = @elapsed compute!(∫εₖˢ_staged)
```

Absolute timings depend on the machine, and the ratio grows with the stencil width; the point is
that materializing the filtered field first speeds up the calculation at the cost of one array.

A filter over `d` directions also needs `d - 1` intermediate arrays for its passes. They are allocated
on the first `compute!` and reused by every later one, and all filtered fields on the same grid and
location share them, so they add at most two arrays per location however many filtered fields are
materialized. They are released after every field that uses them has been garbage collected.

The same reasoning applies to any filtered quantity assembled from operations rather than stored fields.
Wrap the filtered velocities in `Field`s before forming `½(ū² + v̄² + w̄²)`, for instance. This is also why
[`subfilter_stress_tensor`](@ref) materializes its filtered velocities and momentum fluxes internally.

To check whether a given expression is affected, pass it to [`check_filter_staging`](@ref). It walks the
operation tree and warns (returning `false`) if any multi-direction filter is positioned to run fused,
so the fused path does not go unnoticed:

```@repl filters_perf
check_filter_staging(Field(gf(εₖ)) - εₖˡ)         # staged: filtered field materialized first
check_filter_staging(gf(εₖ) - εₖˡ; warn=false)    # fused: filter nested in the subtraction
```

### API reference

```@docs
GaussianFilter
check_filter_staging
```
