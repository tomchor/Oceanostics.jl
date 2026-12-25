# # [Two-dimensional turbulence example](@id two_d_turbulence_example)
#
# In this example we simulate a 2D flow initialized with random-noise velocities and a passive tracer ``c`` with
# a smooth sine/cosine initial condition. We use Oceanostics to close the volume-integrated
# kinetic energy and tracer variance (``c^2``) budgets. We then filter the flow in space, which splits
# its kinetic energy between the scales the filter keeps and the scales it removes, and close the
# budget of each part as well.
#
# Before starting, make sure you have the required packages installed for this example, which can
# be done with
#
# ```julia
# using Pkg
# pkg"add Oceananigans, Oceanostics, CairoMakie, NCDatasets"
# ```

# ## Model and simulation setup

# We begin by creating a model with an isotropic diffusivity and a fourth-order centered
# advection scheme on a 256² grid, with one passive tracer `c`. Using a centered scheme
# avoids numerical dissipation, so the volume-integrated KE and ``c^2`` budgets reduce to purely
# dissipative balances and we can close them against ``\varepsilon_k`` and ``\chi`` alone.

using Oceananigans

grid = RectilinearGrid(size=(256, 256), extent=(2π, 2π), topology=(Periodic, Periodic, Flat))

model = NonhydrostaticModel(grid; timestepper = :RungeKutta3,
                            advection = Centered(order=4),
                            tracers = :c,
                            closure = ScalarDiffusivity(ν=1e-4, κ=1e-3))

# Grid-scale white noise is not really *resolved* by the grid, so instead we build a randomized
# but well-resolved velocity initial condition as a sum of `N_blobs` Gaussian bumps with random
# centers and random amplitudes. Each bump is ``\sigma_b \approx 10\Delta x`` wide and the
# periodic copies of each center are summed in so the resulting field is smooth across the
# periodic boundary. The tracer keeps a smooth sine/cosine pattern.

using Random, Statistics

u, v, w = model.velocities
c = model.tracers.c

Random.seed!(772)
N_blobs = 32
σ_blob  = 10 * minimum_xspacing(grid)
xc      = grid.Lx * rand(N_blobs)
yc      = grid.Ly * rand(N_blobs)
amp_u   = randn(N_blobs) # random Gaussian amplitudes for u
amp_v   = randn(N_blobs) # ... and for v

# Sum of blobs and their periodic images at (dx, dy) ∈ {-Lx, 0, Lx} × {-Ly, 0, Ly}
blob_sum(x, y, amp) = sum(amp[k] * exp(-((x - xc[k] - dx)^2 + (y - yc[k] - dy)^2) / σ_blob^2)
                          for k  in 1:N_blobs,
                              dx in (-grid.Lx, 0, grid.Lx),
                              dy in (-grid.Ly, 0, grid.Ly))

uᵢ(x, y) = blob_sum(x, y, amp_u)
vᵢ(x, y) = blob_sum(x, y, amp_v)
cᵢ(x, y) = sin(2x) * cos(3y) + cos(x) * sin(2y)

set!(model, u=uᵢ, v=vᵢ, c=cᵢ)

u .-= mean(u)
v .-= mean(v)

# We use this model to create a simulation with a `TimeStepWizard` to maximize the Δt

u_max = max(maximum(abs, u), maximum(abs, v)) # peak speed magnitude (not signed max)
Δt = 0.2 * minimum_xspacing(grid) / u_max      # Start with a conservative Δt
simulation = Simulation(model; Δt, stop_time=80)

wizard = TimeStepWizard(cfl=0.8, diffusive_cfl=0.8)
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(5))


# ## Model diagnostics
#
# Up until now we have only used Oceananigans, but we can make use of Oceanostics for the first
# diagnostic we'll set-up: a progress messenger. Here we use a `BasicMessenger`, which,
# as the name suggests, displays only basic information about the simulation

using Oceanostics

progress = ProgressMessengers.BasicMessenger()
simulation.callbacks[:progress] = Callback(progress, IterationInterval(200))

# We define the vorticity `ω`, the kinetic energy `eₖ`, and the dissipation rates `εₖ` and `χ`, which
# we will use to close the KE and tracer variance budgets.

ω  = ∂x(v) - ∂y(u)
eₖ = KineticEnergyEquation.KineticEnergy(model)
εₖ = KineticEnergyEquation.DissipationRate(model)
χ  = TracerVarianceEquation.TracerVarianceDissipationRate(model, :c)

# Note that `KineticEnergyEquation.DissipationRate` (`εₖ`) and `TracerVarianceEquation.TracerVarianceDissipationRate`
# (`χ`) --- which can also be called as `KineticEnergyDissipationRate` and `TracerVarianceDissipationRate` --- are
# implemented using the same kernels as Oceananigans (and therefore use the same interpolations and
# discretizations).

# To close the budgets we also define the relevant volume integrals as scalar outputs. For a 2D
# periodic domain with no forcing or buoyancy, advection and pressure-redistribution terms
# volume-integrate to zero due to incompressibility, so the volume-integrated KE and
# ``c^2`` evolution equations reduce to
#
# ```math
# \frac{d}{dt} \int e_k\, \mathrm{d}V = -\int \varepsilon_k\, \mathrm{d}V,\qquad
# \frac{d}{dt} \int c^2\, \mathrm{d}V = -\int \chi\, \mathrm{d}V.
# ```
#
# A caveat: a discretized version of the continuum KE equation (such as the one above) is not guaranteed to exactly conserve energy at
# the *discrete* level. To get strict discrete conservation of energy one would have to derive a discrete
# KE equation directly from the discrete momentum equations — using both the current and
# previous time-step velocities. We are not doing that here: we compute ``\varepsilon_k``
# from the current model state and difference ``\int e_k\, \mathrm{d}V`` across a time step
# independently. The two relations are consistent in the continuum limit but only approximately
# at the discrete level for a well-resolved flow, so we expect the KE budget to close only approximately.

∫eₖ = Integral(eₖ)
∫c² = Integral(c^2)
∫εₖ = Integral(εₖ)
∫χ  = Integral(χ)

∂ₜ∫eₖ = TimeDerivative(∫eₖ)
∂ₜ∫c² = TimeDerivative(∫c²)

# ## Spatial filtering
#
# Spatial filtering splits a field into a smooth, large-scale (filtered) part and a small-scale
# (subfilter) fluctuation,
#
# ```math
# \psi = \bar{\psi} + \psi', \qquad \psi' \equiv \psi - \bar{\psi},
# ```
#
# where the overbar denotes a weighted local average. We use Oceanostics' [`GaussianFilter`](@ref)
# along both directions, with a kernel standard deviation (which serves as the filter width) of
# ``\sigma = 8\Delta``, a few grid cells. (The grid here is uniform, but [`GaussianFilter`](@ref) also
# supports stretched directions, choosing a fast precomputed-weight path on uniform directions and a
# node-distance path on variably spaced ones.)

Δ = minimum_xspacing(grid)
gfilter = GaussianFilter(; dims=(1, 2), σ=8Δ)

# A filter is applied by calling it on a field or on an operation, and the result is another
# operation. The filtered vorticity, for instance, is

ω̄ = gfilter(ω)

# ### Filtered and subfilter kinetic energy budgets
#
# The filter also splits the kinetic energy in two. One part is the kinetic energy of the filtered
# flow, ``e_k^l = \tfrac{1}{2} \bar u_i \bar u_i`` ([`FilteredKineticEnergy`](@ref)), carried by the
# scales the filter keeps. The other is the subfilter kinetic energy,
# ``e_k^s = \overline{e_k} - e_k^l`` ([`SubFilterKineticEnergy`](@ref)), carried by the scales it
# removes. Each has a budget of its own, derived in the [Filtered kinetic energy equation](@ref) and
# the [Subfilter kinetic energy equation](@ref). In this flow the transport terms integrate to zero
# and there is no buoyancy, so the volume-integrated budgets read
#
# ```math
# \frac{d}{dt} \int e_k^l\, \mathrm{d}V = -\int \Pi_k\, \mathrm{d}V - \int \varepsilon_k^l\, \mathrm{d}V,\qquad
# \frac{d}{dt} \int e_k^s\, \mathrm{d}V = +\int \Pi_k\, \mathrm{d}V - \int \varepsilon_k^s\, \mathrm{d}V.
# ```
#
# The two share the cross-scale kinetic energy flux ([`KineticEnergyCrossScaleFlux`](@ref)),
#
# ```math
# \Pi_k = -\tau_{ij}\,\bar{S}_{ij}, \qquad
# \tau_{ij} = \overline{u_i u_j} - \bar{u}_i \bar{u}_j, \qquad
# \bar{S}_{ij} = \tfrac{1}{2}\left(\partial_j \bar{u}_i + \partial_i \bar{u}_j\right),
# ```
#
# where ``\tau_{ij}`` is the subfilter stress tensor and ``\bar{S}_{ij}`` is the strain rate of the
# filtered velocity. ``\Pi_k > 0`` is a forward (downscale) transfer from the filtered to the subfilter
# scales, and ``\Pi_k < 0`` is backscatter from small to large scales, which is prominent in
# two-dimensional turbulence and its inverse energy cascade (see
# [Aluie et al. (2018)](https://doi.org/10.1175/JPO-D-17-0100.1)). Each part is dissipated at a rate
# of its own: ``\varepsilon_k^l`` ([`FilteredKineticEnergyDissipationRate`](@ref)) is the dissipation
# rate of the filtered flow, and ``\varepsilon_k^s = \overline{\varepsilon_k} - \varepsilon_k^l``
# ([`SubFilterKineticEnergyDissipationRate`](@ref)) is what is left of the total. Every one of these
# diagnostics takes the same filter object:

eₖˡ = FilteredKineticEnergy(model, gfilter)
eₖˢ = SubFilterKineticEnergy(model, gfilter)
Πₖ  = KineticEnergyCrossScaleFlux(model, gfilter)
εₖˡ = FilteredKineticEnergyDissipationRate(model, gfilter)
εₖˢ = SubFilterKineticEnergyDissipationRate(model, gfilter)

∫Πₖ  = Integral(Πₖ)
∫εₖˡ = Integral(εₖˡ)
∫εₖˢ = Integral(εₖˢ)

∂ₜ∫eₖˡ = TimeDerivative(Integral(eₖˡ))
∂ₜ∫eₖˢ = TimeDerivative(Integral(eₖˢ))

# ### Filter width and subfilter tracer flux
#
# Two more sets of diagnostics illustrate what a filter does, and we will plot them at a single time.
# The first is the vorticity filtered at a narrower and at a wider width than the ``8\Delta`` above,
# ``4\Delta`` and ``16\Delta``. A filter can also be built already applied to a field, which is what
# we do here:

ω̄₄  = GaussianFilter(ω; dims=(1, 2), σ=4Δ)
ω̄₁₆ = GaussianFilter(ω; dims=(1, 2), σ=16Δ)

# The second is the subfilter tracer flux, ``\tau_i = \overline{u_i c} - \bar{u}_i \bar{c}``: the
# difference between the filtered advective flux and the flux carried by the filtered fields, which
# is the transport of ``c`` by scales smaller than the filter width.
# [`subfilter_covariance`](@ref Oceanostics.FlowDiagnostics.subfilter_covariance) computes this kind
# of second moment for any pair of fields:

c̄  = gfilter(c)
τx = subfilter_covariance(u, c, gfilter)   # overline(u c) - ū c̄
τy = subfilter_covariance(v, c, gfilter)
τ  = √(τx^2 + τy^2)                       # subfilter flux magnitude

# ## Output
#
# We use three NetCDF writers. A *visualization* writer outputs the 2D snapshot fields and a *budget*
# writer only the (cheap) integrated scalars, both on `TimeInterval(0.6)`. Separating the two avoids
# writing the heavy 2D fields twice per output time.
#
# Each tendency (`∂ₜ∫eₖ`, `∂ₜ∫c²`, `∂ₜ∫eₖˡ` and `∂ₜ∫eₖˢ`) is its own entry in the budget writer's
# `outputs`, which is how the writer recognizes a `TimeDerivative` and registers the callback that
# updates it on the iteration before each output as well as at the output; a `TimeDerivative` inside a
# larger operation gets no such callback. The difference therefore spans one model time step. It is a
# backward difference centered at `t - Δt/2`, while the source terms are evaluated at `t`, so the
# budgets close to first order in the model time step.

using NCDatasets
filename = "two_dimensional_turbulence"

simulation.output_writers[:nc] = NetCDFWriter(model, (; ω, ω̄, Πₖ, c),
                                              filename = joinpath(@__DIR__, filename),
                                              schedule = TimeInterval(0.6),
                                              overwrite_files = true)

budget_outputs = (; ∂ₜ∫eₖ, ∂ₜ∫c², ∫εₖ, ∫χ, ∂ₜ∫eₖˡ, ∂ₜ∫eₖˢ, ∫Πₖ, ∫εₖˡ, ∫εₖˢ)

simulation.output_writers[:budget] = NetCDFWriter(model, budget_outputs,
                                                  filename = joinpath(@__DIR__, filename * "_budget"),
                                                  schedule = TimeInterval(0.6),
                                                  overwrite_files = true)

# The third writer fires once, at `t_snapshot`, by which time the flow has stirred the tracer into
# filaments. It stores the vorticity at the two extra filter widths and the subfilter tracer flux.

t_snapshot = 30

simulation.output_writers[:snapshot] = NetCDFWriter(model, (; ω̄₄, ω̄₁₆, c̄, τ),
                                                    filename = joinpath(@__DIR__, filename * "_snapshot"),
                                                    schedule = SpecifiedTimes(t_snapshot),
                                                    overwrite_files = true)


# ## Run the simulation and process results
#
# To run the simulation:

run!(simulation)

# Read visualization snapshots from the `:nc` writer.

using Logging                                   #hide
## the NetCDF reader warns on every series that it does not read boundary conditions back #hide
Logging.disable_logging(Logging.Warn)           #hide
snap_filepath = simulation.output_writers[:nc].filepath
ω_t  = FieldTimeSeries(snap_filepath, "ω")
ω̄_t  = FieldTimeSeries(snap_filepath, "ω̄")
Πₖ_t = FieldTimeSeries(snap_filepath, "Πₖ")
c_t  = FieldTimeSeries(snap_filepath, "c")
times = c_t.times
Logging.disable_logging(Logging.BelowMinLevel)  #hide
nothing #hide

# Read the budget scalars from the `:budget` writer. Every record carries the four tendencies and
# their source terms at the same time. The first record has no earlier state to difference against
# and is written as zero, so the budgets start from the second.

bud_filepath = simulation.output_writers[:budget].filepath
ds_bud = NCDataset(bud_filepath)
nb     = 2:length(ds_bud["time"])

t_bud    = ds_bud["time"][nb]
deₖdt    = ds_bud["∂ₜ∫eₖ"][nb]
dc²dt    = ds_bud["∂ₜ∫c²"][nb]
εₖ_bud   = ds_bud["∫εₖ"][nb]
χ_bud    = ds_bud["∫χ"][nb]
deₖˡdt   = ds_bud["∂ₜ∫eₖˡ"][nb]
deₖˢdt   = ds_bud["∂ₜ∫eₖˢ"][nb]
Πₖ_bud   = ds_bud["∫Πₖ"][nb]
εₖˡ_bud  = ds_bud["∫εₖˡ"][nb]
εₖˢ_bud  = ds_bud["∫εₖˢ"][nb]
close(ds_bud)

# Budget residuals in sum-to-zero form: the negative tendency plus the source terms. Plotting every
# curve with these signs makes them add up to the residual, which stays near zero.
eₖ_resid  = @. -deₖdt - εₖ_bud
c²_resid  = @. -dc²dt - χ_bud
eₖˡ_resid = @. -deₖˡdt - Πₖ_bud - εₖˡ_bud
eₖˢ_resid = @. -deₖˢdt + Πₖ_bud - εₖˢ_bud

using Test                                #hide
rms(x) = √(sum(abs2, x) / length(x))      #hide
## The kinetic energy budget closes to 2.0% of either term and the tracer variance one to 0.8%.        #hide
@test rms(eₖ_resid) < 0.03 * rms(deₖdt)   #hide
@test rms(eₖ_resid) < 0.03 * rms(εₖ_bud)   #hide
@test rms(c²_resid) < 0.01 * rms(dc²dt)   #hide
@test rms(c²_resid) < 0.01 * rms(χ_bud)    #hide
## The filtered and subfilter budgets close against their two largest terms (measured 1.9% and 1.6%,  #hide
## 0.7% and 1.0%).                                                                                    #hide
@test rms(eₖˡ_resid) < 0.04 * rms(deₖˡdt)   #hide
@test rms(eₖˡ_resid) < 0.04 * rms(Πₖ_bud)    #hide
@test rms(eₖˢ_resid) < 0.02 * rms(deₖˢdt)   #hide
@test rms(eₖˢ_resid) < 0.02 * rms(Πₖ_bud)    #hide
## The two parts add up to the whole, energies and dissipation rates alike, to the single precision   #hide
## of the output.                                                                                     #hide
@test deₖˡdt .+ deₖˢdt ≈ deₖdt rtol=1e-5     #hide
@test εₖˡ_bud .+ εₖˢ_bud ≈ εₖ_bud rtol=1e-5  #hide
## Both parts are dissipated, at every time.                                                          #hide
@test all(εₖˡ_bud .> 0)                      #hide
@test all(εₖˢ_bud .> 0)                      #hide
## The inverse cascade, which the discussion below rests on: over the run the cross-scale flux is     #hide
## upscale, the subfilter scales lose more energy to it than to their own dissipation, and the        #hide
## filtered scales gain more from it than they dissipate.                                             #hide
@test sum(Πₖ_bud) < 0                        #hide
@test -sum(Πₖ_bud) > sum(εₖˢ_bud)            #hide
@test sum(deₖˡdt) > 0;                       #hide


# ## Plotting
#
# We use Makie.jl, which has recipes for Oceananigans `Field`s.

using CairoMakie

set_theme!(Theme(fontsize = 20))
fig = Figure()

axis_kwargs = (aspect = DataAspect(),
               height = 250, width = 250,
               xticksvisible = false, yticksvisible = false,
               xticklabelsvisible = false, yticklabelsvisible = false)

ax_ω = Axis(fig[2, 1]; title = "Vorticity ω",          axis_kwargs...)
ax_ω̄ = Axis(fig[2, 2]; title = "Filtered vorticity ω̄", axis_kwargs...)
ax_Π = Axis(fig[2, 3]; title = "Cross-scale flux Πₖ",  axis_kwargs...)
ax_c = Axis(fig[2, 4]; title = "Tracer c",             axis_kwargs...)

# Each frame is one visualization snapshot.

n = Observable(1)

ωₙ = @lift ω_t[$n]
ω̄ₙ = @lift ω̄_t[$n]
Πₙ = @lift Πₖ_t[$n]
cₙ = @lift c_t[$n]

# The vorticity and its filtered counterpart share a color range and a colorbar, so the second shows
# what the filter keeps of the first. The cross-scale flux weakens by more than an order of magnitude
# as the flow decays, so we set its color range from the snapshot halfway through the run and let the
# early frames saturate.

Πlim = maximum(abs, Πₖ_t[length(times) ÷ 2])

hm_ω = heatmap!(ax_ω, ωₙ, colormap = :balance, colorrange = (-10, 10))
hm_ω̄ = heatmap!(ax_ω̄, ω̄ₙ, colormap = :balance, colorrange = (-10, 10))
Colorbar(fig[3, 1:2], hm_ω; vertical=false, height=8, ticklabelsize=12)

hm_Π = heatmap!(ax_Π, Πₙ, colormap = :balance, colorrange = (-Πlim, Πlim))
Colorbar(fig[3, 3], hm_Π; vertical=false, height=8, ticklabelsize=12)

hm_c = heatmap!(ax_c, cₙ, colormap = :balance, colorrange = (-1.5, 1.5))
Colorbar(fig[3, 4], hm_c; vertical=false, height=8, ticklabelsize=12)

# The four volume-integrated budgets go below the snapshots. Each panel shows the negative tendency
# and the source terms, which sum to the residual.

budget_kwargs = (height = 180, xticklabelsize = 14, yticklabelsize = 14)
legend_kwargs = (labelsize = 10, position = :rt, orientation = :horizontal)

ax_eₖbud = Axis(fig[4, 1:2]; title = "Kinetic energy budget", budget_kwargs...)
lines!(ax_eₖbud, t_bud, -deₖdt,   label = "-d(∫eₖ)/dt")
lines!(ax_eₖbud, t_bud, -εₖ_bud,  label = "-∫εₖ dV")
lines!(ax_eₖbud, t_bud, eₖ_resid, label = "residual", color = :black, linestyle = :dash)
axislegend(ax_eₖbud; legend_kwargs...)

ax_c²bud = Axis(fig[4, 3:4]; title = "Tracer variance budget", budget_kwargs...)
lines!(ax_c²bud, t_bud, -dc²dt,   label = "-d(∫c²)/dt")
lines!(ax_c²bud, t_bud, -χ_bud,   label = "-∫χ dV")
lines!(ax_c²bud, t_bud, c²_resid, label = "residual", color = :black, linestyle = :dash)
axislegend(ax_c²bud; legend_kwargs...)

ax_eₖˡbud = Axis(fig[5, 1:2]; title = "Filtered kinetic energy budget", xlabel = "Time", budget_kwargs...)
lines!(ax_eₖˡbud, t_bud, -deₖˡdt,   label = "-d(∫eₖˡ)/dt")
lines!(ax_eₖˡbud, t_bud, -Πₖ_bud,   label = "-∫Πₖ dV")
lines!(ax_eₖˡbud, t_bud, -εₖˡ_bud,  label = "-∫εₖˡ dV")
lines!(ax_eₖˡbud, t_bud, eₖˡ_resid, label = "residual", color = :black, linestyle = :dash)
axislegend(ax_eₖˡbud; legend_kwargs...)

ax_eₖˢbud = Axis(fig[5, 3:4]; title = "Subfilter kinetic energy budget", xlabel = "Time", budget_kwargs...)
lines!(ax_eₖˢbud, t_bud, -deₖˢdt,   label = "-d(∫eₖˢ)/dt")
lines!(ax_eₖˢbud, t_bud, Πₖ_bud,    label = "∫Πₖ dV")
lines!(ax_eₖˢbud, t_bud, -εₖˢ_bud,  label = "-∫εₖˢ dV")
lines!(ax_eₖˢbud, t_bud, eₖˢ_resid, label = "residual", color = :black, linestyle = :dash)
axislegend(ax_eₖˢbud; legend_kwargs...)

# Time marker on the budget panels (using the snapshot time shown in the heatmaps)

tₙ = @lift times[$n]
for ax in (ax_eₖbud, ax_c²bud, ax_eₖˡbud, ax_eₖˢbud)
    vlines!(ax, tₙ, color = :black, linestyle = :dot)
end

title = @lift "Time = " * string(round(times[$n], digits=2))
Label(fig[1, 1:4], title, fontsize=24, tellwidth=false);

# Adjust the total figure size based on our panels and record a movie.

resize_to_layout!(fig)
@info "Animating..."
record(fig, filename * ".mp4", 1:length(times), framerate=24) do i
    n[] = i
end
nothing #hide

# ![](two_dimensional_turbulence.mp4)
#
# The top row shows the flow. The filter keeps the vortices and removes the thin filaments between
# them, and the cross-scale flux is concentrated in the strained regions around and between vortices,
# where the filtered strain ``\bar{S}_{ij}`` is largest. Red (``\Pi_k > 0``) marks a forward transfer
# to the subfilter scales and blue (``\Pi_k < 0``) marks backscatter to the filtered scales.
#
# The four bottom panels show the volume-integrated budgets. In the first two, the negative tendency
# ``-d/dt`` of the integrated quantity is plotted alongside ``-\int \varepsilon_k\, \mathrm{d}V``
# (respectively ``-\int \chi\, \mathrm{d}V``), the only source term that survives volume-integration
# for a periodic incompressible flow with a centered advection scheme. With the tendency negated, the
# two curves add up to the residual, which stays near zero.
#
# The last two panels split the kinetic energy budget across the filter scale. Integrated over the
# domain, the cross-scale flux is negative for nearly the whole run: the subfilter scales hand kinetic
# energy up to the filtered ones, which is the inverse energy cascade of two-dimensional turbulence.
# Over the run the subfilter scales lose more energy to that transfer than to their own dissipation,
# and the filtered scales gain more from it than they dissipate, so the kinetic energy of the filtered
# flow grows while the total decays. The two residuals add up to the residual of the first panel,
# since the two parts add up to the whole.

# ## Filter width
#
# The amount of structure that survives a filter depends on its width: the wider the kernel, the more
# scales are averaged away. We read what the snapshot writer stored at `t_snapshot`, which is its last
# record, since a writer also stores the initial state. We then plot the vorticity at that time next
# to its filtered versions at the three widths. The ``8\Delta`` one comes from the visualization
# writer, which has it at every output time.

Logging.disable_logging(Logging.Warn)           #hide
snapshot_filepath = simulation.output_writers[:snapshot].filepath
ω̄₄_snapshot  = FieldTimeSeries(snapshot_filepath, "ω̄₄")[end]
ω̄₁₆_snapshot = FieldTimeSeries(snapshot_filepath, "ω̄₁₆")[end]
c̄_snapshot   = FieldTimeSeries(snapshot_filepath, "c̄")[end]
τ_snapshot   = FieldTimeSeries(snapshot_filepath, "τ")[end]
Logging.disable_logging(Logging.BelowMinLevel)  #hide
## the last record is the snapshot, as the text above assumes                             #hide
@test NCDataset(ds -> ds["time"][end], snapshot_filepath) ≈ t_snapshot                    #hide

n_snapshot = findfirst(≈(t_snapshot), times)

sweep = [("ω", ω_t[n_snapshot]), ("ω̄, σ = 4Δ", ω̄₄_snapshot), ("ω̄, σ = 8Δ", ω̄_t[n_snapshot]), ("ω̄, σ = 16Δ", ω̄₁₆_snapshot)]

fig_sweep = Figure()
for (i, (label, field)) in enumerate(sweep)
    ax = Axis(fig_sweep[1, i]; title = label, axis_kwargs...)
    hm = heatmap!(ax, field; colormap = :balance, colorrange = (-10, 10))
    i == length(sweep) && Colorbar(fig_sweep[1, i + 1], hm)
end

resize_to_layout!(fig_sweep)
fig_sweep

# Wider kernels progressively erase smaller scales. At ``4\Delta`` the thin filaments are gone and the
# vortices remain, and at ``16\Delta`` the vortices themselves are smeared into broad, weak patches.

# ## Subfilter tracer flux
#
# Finally we plot the tracer, its filtered version, and the magnitude of the subfilter tracer flux,
# also at `t_snapshot`:

fig_τ = Figure()
ax_c  = Axis(fig_τ[1, 1]; title = "Tracer c",      axis_kwargs...)
ax_c̄  = Axis(fig_τ[1, 2]; title = "Filtered c̄",    axis_kwargs...)
ax_τ  = Axis(fig_τ[1, 3]; title = "Subfilter |τ|", axis_kwargs...)

heatmap!(ax_c, c_t[n_snapshot]; colormap = :balance, colorrange = (-1, 1))
heatmap!(ax_c̄, c̄_snapshot;      colormap = :balance, colorrange = (-1, 1))
hm_τ = heatmap!(ax_τ, τ_snapshot; colormap = :magma)
Colorbar(fig_τ[1, 4], hm_τ)

resize_to_layout!(fig_τ)
fig_τ

# The subfilter flux is largest along the thin tracer filaments, the small-scale structure that the
# filtered fields ``\bar{u}_i\,\bar{c}`` cannot represent on their own.
