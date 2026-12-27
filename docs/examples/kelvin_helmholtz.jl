# # [Kelvin-Helmholtz instability](@id kelvin_helmholtz_example)
#
# In this example we simulate a Kelvin-Helmholtz instability in three dimensions, at the scales of a
# shear layer in the ocean thermocline, as a large-eddy simulation (LES). The billow rolls up, breaks
# into turbulence and mixes the stratification. We use Oceanostics to follow the energy through that
# life cycle. We close the volume-integrated budgets of the kinetic energy, the available potential
# energy and the background potential energy, and then split the first two between the scales that a
# horizontal filter keeps and the scales that it removes.
#
# Before starting, make sure you have the required packages installed for this example, which can be
# done with
#
# ```julia
# using Pkg
# pkg"add Oceananigans, Oceanostics, CairoMakie, NCDatasets"
# ```

# ## Parameters and grid

using Oceananigans

# The shear layer has a half-width `h` of two meters and a velocity difference of `2U`, 20 cm/s,
# across it. The buoyancy difference across the layer follows from the gradient Richardson number at
# its center, `Ri₀`, which we set below the classical stability threshold of 1/4. The advective time
# scale `τ = h / U` is 20 seconds, and we measure time in units of it.

h   = 2      # [m]     half-width of the shear layer
U   = 0.1    # [m s⁻¹] half the velocity difference across the layer
Ri₀ = 0.1    # []      gradient Richardson number at the center of the layer

B₀ = Ri₀ * U^2 / h   # [m s⁻²] half the buoyancy difference across the layer
τ  = h / U           # [s]     advective time scale

# The domain is one wavelength of the most unstable Kelvin-Helmholtz mode long (`k_max = 0.4446 / h`;
# [Michalke, 1964](https://doi.org/10.1017/S0022112064000908)), so that the perturbation we seed below
# fits periodically, half as wide, and ten half-widths deep. It is periodic in both horizontal
# directions and bounded in the vertical, with cells a little under half a meter on each side:

k_max = 0.4446 / h   # [m⁻¹] most unstable wavenumber (Michalke, 1964)

Lx = 2π / k_max      # [m] one most-unstable wavelength, about 28 m
Ly = Lx / 2
Lz = 10h

grid = RectilinearGrid(size=(64, 32, 48), x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=(-Lz/2, Lz/2),
                       topology=(Periodic, Periodic, Bounded))

# ## Closure and model
#
# At these scales the Reynolds number is of order 10⁵, far beyond what the grid resolves, so we model
# the unresolved turbulence with the Smagorinsky-Lilly closure. We give it a turbulent Prandtl number
# of 1/3, a common choice in LES, which makes it diffuse buoyancy three times as fast as momentum, and
# we turn off its stability correction (`Cb = 0`), which would otherwise reduce the eddy diffusivity
# where the stratification is stable:

closure = SmagorinskyLilly(C=0.2, Cb=0, Pr=1/3)

# The advection scheme is centered, which adds no dissipation of its own, so every sink in the budgets
# below is one that the closure applies and that Oceanostics computes. The price of a centered scheme
# is that it leaves grid-scale ripples wherever a gradient sharpens faster than the closure diffuses
# it, as happens at the interfaces that the billow stretches. The potential energy budgets are
# sensitive to those ripples, since the sorted reference state they are measured against counts every
# one of them. The two choices above keep the buoyancy smooth enough on this grid.

model = NonhydrostaticModel(grid; timestepper = :RungeKutta3,
                            advection = Centered(order=4),
                            closure,
                            buoyancy = BuoyancyTracer(), tracers = :b)

# ## Initial condition
#
# We use hyperbolic tangent profiles with the same length scale `h` for the shear flow and for the
# stratification, which puts the minimum of the gradient Richardson number `N² / (∂u/∂z)²`, equal to
# `Ri₀`, at the center of the layer. To start the instability we perturb the vertical velocity with
# the most unstable mode `sin(k_max x - π)`, confined to the shear layer by a Gaussian envelope,
# and add noise to it, which seeds the three-dimensional motions that later break the billow. The
# phase `π` places the billow at the center of the domain. We seed the random number generator so
# the run is reproducible:

shear_flow(x, y, z) = U * tanh(z / h)
stratification(x, y, z) = B₀ * tanh(z / h)
perturbation(x, y, z) = 0.05U * exp(-(z / h)^2) * (sin(k_max * x - π) + 0.2 * randn())

using Random
Random.seed!(43)
set!(model, u=shear_flow, b=stratification, w=perturbation)

# ## Simulation
#
# We run for one hour, 180 advective time scales, with an adaptive time step:

Δx = minimum_xspacing(grid)
simulation = Simulation(model, Δt = 0.2 * Δx / U, stop_time = 180τ)
conjure_time_step_wizard!(simulation, IterationInterval(2), cfl=0.8, max_Δt=τ)

# ## Model diagnostics
#
# We set-up a progress messenger using the `TimedMessenger`, which displays, among other
# information, the time step duration

using Oceanostics

progress = ProgressMessengers.TimedMessenger()
simulation.callbacks[:progress] = Callback(progress, IterationInterval(200))

# We can also define some useful diagnostics of the flow, starting with the `GradientRichardsonNumber`

Ri = GradientRichardsonNumber(model)

# We also set-up the `QVelocityGradientTensorInvariant`, which is usually used for visualizing
# vortices in the flow:

Q = QVelocityGradientTensorInvariant(model)

# Q is one of the velocity gradient tensor invariants and it measures the amount of vorticity versus
# the strain in the flow and, when it's positive, indicates a vortex. This method of vortex
# visualization is called the [Q-criterion](https://tinyurl.com/mwv6fskc).

# ### Kinetic, available potential and background potential energy budgets
#
# A Kelvin-Helmholtz billow takes kinetic energy from the shear flow and stores part of it as
# available potential energy (APE), by lifting dense fluid over light fluid. The closure then
# dissipates both. The APE it dissipates goes into mixing, which raises the background potential
# energy (BPE), the potential energy the fluid would have if it were rearranged adiabatically into its
# state of minimum potential energy. In this domain, periodic in the horizontal and with free-slip,
# insulating walls at the top and bottom, every transport term integrates to zero and the three
# volume-integrated budgets read
#
# ```math
# \frac{d}{dt}\int e_k\, \mathrm{d}V = +\int w b_r\, \mathrm{d}V - \int \varepsilon_k\, \mathrm{d}V, \qquad
# \frac{d}{dt}\int e_a\, \mathrm{d}V = -\int w b_r\, \mathrm{d}V - \int \varepsilon_a\, \mathrm{d}V, \qquad
# \frac{d}{dt}\int e_b\, \mathrm{d}V = +\int \varepsilon_a\, \mathrm{d}V + \int \Phi\, \mathrm{d}V .
# ```
#
# The kinetic energy ``e_k`` ([`KineticEnergy`](@ref Oceanostics.KineticEnergyEquation.KineticEnergy))
# and the available potential energy ``e_a`` ([`AvailablePotentialEnergy`](@ref)) exchange through the
# conversion ``w b_r`` ([`AvailablePotentialToKineticEnergyConversion`](@ref)), where
# ``b_r = b - b^\star(z)`` is the buoyancy anomaly from the reference profile. The closure dissipates
# them at the rates ``\varepsilon_k``
# ([`KineticEnergyDissipationRate`](@ref Oceanostics.KineticEnergyEquation.DissipationRate)) and
# ``\varepsilon_a`` ([`AvailablePotentialEnergyDissipationRate`](@ref)). The second is a source of the
# background potential energy ``e_b`` ([`BackgroundPotentialEnergy`](@ref)), next to the vertical
# diffusive buoyancy flux ``\Phi``
# ([`PotentialEnergyDiffusiveVerticalBuoyancyFlux`](@ref Oceanostics.PotentialEnergyEquation.DiffusiveVerticalBuoyancyFlux)),
# which is the work that diffusion does on the reference state itself. The
# [Available potential energy equation](@ref) and the [Background potential energy equation](@ref)
# pages derive the last two budgets, and the [Lock release](@ref lock_release_example) example closes
# the first two with a constant viscosity and diffusivity.
#
# The potential energy terms are measured against the reference state, the buoyancy field sorted into
# a stable column, which [`reference_height`](@ref) builds. Sorting is the expensive part, so we sort
# once, into a column with `VerticalSort`, and let every diagnostic look its reference height up in
# that column with [`ProfileLookup`](@ref):

b = model.tracers.b

z✶_column = reference_height(model, method=VerticalSort())
lookup    = ProfileLookup(z✶_column)
z✶        = reference_height(model, method=lookup)

eₖ  = KineticEnergy(model)
εₖ  = KineticEnergyDissipationRate(model)
eₐ  = AvailablePotentialEnergy(model, z✶)
e_b = BackgroundPotentialEnergy(model, z✶)
wbᵣ = AvailablePotentialToKineticEnergyConversion(model, z✶)
εₐ  = AvailablePotentialEnergyDissipationRate(model, z✶)
Φ   = PotentialEnergyDiffusiveVerticalBuoyancyFlux(model)

# The budgets only need the volume integrals of these terms and the time derivatives of the three
# energies:

∫wbᵣ = Integral(wbᵣ)
∫εₖ  = Integral(εₖ)
∫εₐ  = Integral(εₐ)
∫Φ   = Integral(Φ)

∂ₜ∫eₖ  = TimeDerivative(Integral(eₖ))
∂ₜ∫eₐ  = TimeDerivative(Integral(eₐ))
∂ₜ∫e_b = TimeDerivative(Integral(e_b))

# ### Filtered budgets
#
# The billow passes energy on to ever smaller scales, which a filtering analysis in the spirit of
# [Aluie et al. (2018)](https://doi.org/10.1175/JPO-D-17-0100.1) follows. A low-pass filter (overbar)
# splits each energy into the energy of the filtered fields and a subfilter remainder,
# ``e_k = e_k^l + e_k^s`` and ``e_a = e_a^l + e_a^s`` once volume integrated. We use a box filter along
# both horizontal directions, since the available potential energy diagnostics accept only horizontal
# filters. A box filter is specified by its stencil size `N` in grid points, and `N = 9` spans about
# four meters, the initial thickness of the shear layer:

bfilter = BoxFilter(; dims=(1, 2), N=9)

# The filtered kinetic energy ``e_k^l = \tfrac{1}{2}\overline{u}_i\overline{u}_i``
# ([`FilteredKineticEnergy`](@ref)) and the available potential energy of the filtered buoyancy
# ``e_a^l = e_a(\bar b, z)`` ([`FilteredAvailablePotentialEnergy`](@ref)) have the budgets
#
# ```math
# \frac{d}{dt} \int e_k^l\, \mathrm{d}V
#   = +\int \overline{w}\,\overline{b_r}\, \mathrm{d}V - \int \Pi_k\, \mathrm{d}V - \int \varepsilon_k^l\, \mathrm{d}V, \qquad
# \frac{d}{dt} \int e_a^l\, \mathrm{d}V
#   = -\int \overline{w}\,\overline{b_r}\, \mathrm{d}V - \int \Pi_a\, \mathrm{d}V - \int \varepsilon_a^l\, \mathrm{d}V
#     + \int R^l\, \mathrm{d}V ,
# ```
#
# derived in the [Filtered kinetic energy equation](@ref) and the
# [Filtered available potential energy equation](@ref). The two exchange through the conversion
# ``\overline{w}\,\overline{b_r}`` ([`FilteredAvailablePotentialToKineticEnergyConversion`](@ref)) and
# are dissipated at the rates ``\varepsilon_k^l`` ([`FilteredKineticEnergyDissipationRate`](@ref)) and
# ``\varepsilon_a^l`` ([`FilteredAvailablePotentialEnergyDissipationRate`](@ref)). Each also loses
# energy to the subfilter scales, through the cross-scale fluxes ``\Pi_k``
# ([`KineticEnergyCrossScaleFlux`](@ref)) and ``\Pi_a``
# ([`AvailablePotentialEnergyCrossScaleFlux`](@ref)). The last term is the reference tendency ``R^l``
# ([`FilteredAvailablePotentialEnergyReferenceTendency`](@ref)), the rate at which the sorted profile
# ``b^\star``, which mixing reshapes, changes the filtered APE. Unlike its full-field counterpart it
# does not integrate to zero.

eₖˡ = FilteredKineticEnergy(model, bfilter)
Πₖ  = KineticEnergyCrossScaleFlux(model, bfilter)
εₖˡ = FilteredKineticEnergyDissipationRate(model, bfilter)

# The available potential energy diagnostics share the sorted column through the same `lookup`, and
# ``R^l`` integrates the time derivative of its profile. Reading a `TimeDerivative` does not update
# it, so a callback does, on the iteration before each output and at the output:

∂ₜb✶ = TimeDerivative(reference_buoyancy(z✶_column))
simulation.callbacks[:∂ₜb✶] = Callback(∂ₜb✶, PrecedingIterations(TimeInterval(3τ)))

eₐˡ = FilteredAvailablePotentialEnergy(model, bfilter; method=lookup)
w̄b̄ᵣ = FilteredAvailablePotentialToKineticEnergyConversion(model, bfilter; method=lookup)
Πₐ  = AvailablePotentialEnergyCrossScaleFlux(model, bfilter; method=lookup)
εₐˡ = FilteredAvailablePotentialEnergyDissipationRate(model, bfilter; method=lookup)
Rˡ  = FilteredAvailablePotentialEnergyReferenceTendency(model, bfilter, ∂ₜb✶; method=lookup)

∫w̄b̄ᵣ = Integral(w̄b̄ᵣ)
∫Πₖ  = Integral(Πₖ)
∫εₖˡ = Integral(εₖˡ)
∫Πₐ  = Integral(Πₐ)
∫εₐˡ = Integral(εₐˡ)
∫Rˡ  = Integral(Rˡ)

∂ₜ∫eₖˡ = TimeDerivative(Integral(eₖˡ))
∂ₜ∫eₐˡ = TimeDerivative(Integral(eₐˡ))

# The budgets of the subfilter energies need no diagnostics of their own here. Each subfilter term is
# what is left of the full term once the filtered one is taken out, so we will get those budgets by
# subtraction. The [Rayleigh-Taylor instability](@ref rayleigh_taylor_example) example computes the
# subfilter terms directly.

# ## Output
#
# A single NetCDF writer stores, every three advective time scales, vertical slices in `x` and `z` of
# the six fields the movie shows and the tendencies and volume integrals of the five budgets. The
# `indices` that cut the slices leave the volume integrals whole, since those have no spatial dimension
# left to slice. Each tendency is its own entry in `outputs`, which is how the writer recognizes a
# `TimeDerivative` and updates it on the iteration before each output as well as at the output.

using NCDatasets
filename = "kelvin_helmholtz"

outputs = (; b, Q, Ri, Πₖ, Πₐ, εₐ,
             ∂ₜ∫eₖ, ∂ₜ∫eₐ, ∂ₜ∫e_b, ∫wbᵣ, ∫εₖ, ∫εₐ, ∫Φ,
             ∂ₜ∫eₖˡ, ∂ₜ∫eₐˡ, ∫w̄b̄ᵣ, ∫Πₖ, ∫εₖˡ, ∫Πₐ, ∫εₐˡ, ∫Rˡ)

simulation.output_writers[:nc] = NetCDFWriter(model, outputs,
                                              filename = joinpath(@__DIR__, filename),
                                              schedule = TimeInterval(3τ),
                                              indices = (:, 1, :),
                                              overwrite_files = true)

# ## Run the simulation and process results
#
# To run the simulation:

run!(simulation)

# Now we'll read the slices back as `FieldTimeSeries`

using Logging                                   #hide
## the NetCDF reader warns on every series that it does not read boundary conditions back #hide
Logging.disable_logging(Logging.Warn)           #hide
filepath = simulation.output_writers[:nc].filepath
b_t  = FieldTimeSeries(filepath, "b")
Q_t  = FieldTimeSeries(filepath, "Q")
Ri_t = FieldTimeSeries(filepath, "Ri")
Πₖ_t = FieldTimeSeries(filepath, "Πₖ")
Πₐ_t = FieldTimeSeries(filepath, "Πₐ")
εₐ_t = FieldTimeSeries(filepath, "εₐ")
times = b_t.times
nothing #hide

# Every record carries the tendencies and their source terms at the same time, and each volume
# integral comes back as a `FieldTimeSeries` of a single point, which `interior` turns into a vector.
# The first record of a tendency has no earlier state to difference against and is written as zero,
# so the budgets start from the second.

nb    = 2:length(times)
t_bud = times[nb] ./ τ
budget_term(name) = interior(FieldTimeSeries(filepath, name), 1, 1, 1, nb)

deₖdt   = budget_term("∂ₜ∫eₖ")
deₐdt   = budget_term("∂ₜ∫eₐ")
de_bdt  = budget_term("∂ₜ∫e_b")
wbᵣ_bud = budget_term("∫wbᵣ")
εₖ_bud  = budget_term("∫εₖ")
εₐ_bud  = budget_term("∫εₐ")
Φ_bud   = budget_term("∫Φ")

deₖˡdt  = budget_term("∂ₜ∫eₖˡ")
deₐˡdt  = budget_term("∂ₜ∫eₐˡ")
w̄b̄ᵣ_bud = budget_term("∫w̄b̄ᵣ")
Πₖ_bud  = budget_term("∫Πₖ")
εₖˡ_bud = budget_term("∫εₖˡ")
Πₐ_bud  = budget_term("∫Πₐ")
εₐˡ_bud = budget_term("∫εₐˡ")
Rˡ_bud  = budget_term("∫Rˡ")
Logging.disable_logging(Logging.BelowMinLevel)  #hide
nothing #hide

# The subfilter terms follow by subtraction. The subfilter reference tendency is minus the filtered
# one, since the full-field reference tendency integrates to zero:

deₖˢdt   = deₖdt .- deₖˡdt       # tendency of the subfilter kinetic energy
deₐˢdt   = deₐdt .- deₐˡdt       # ... and of the subfilter APE
τwbᵣ_bud = wbᵣ_bud .- w̄b̄ᵣ_bud    # subfilter conversion, ∫τ(w, bᵣ) dV
εₖˢ_bud  = εₖ_bud .- εₖˡ_bud     # subfilter kinetic energy dissipation
εₐˢ_bud  = εₐ_bud .- εₐˡ_bud     # subfilter APE dissipation
Rˢ_bud   = -Rˡ_bud               # subfilter reference tendency
nothing #hide

# Residuals in sum-to-zero form: each negative tendency plus its sources, so the plotted curves add
# to it

eₖ_resid  = @. -deₖdt + wbᵣ_bud - εₖ_bud
eₐ_resid  = @. -deₐdt - wbᵣ_bud - εₐ_bud
e_b_resid = @. -de_bdt + εₐ_bud + Φ_bud

eₖˡ_resid = @. -deₖˡdt + w̄b̄ᵣ_bud - Πₖ_bud - εₖˡ_bud
eₐˡ_resid = @. -deₐˡdt - w̄b̄ᵣ_bud - Πₐ_bud - εₐˡ_bud + Rˡ_bud

eₖˢ_resid = @. -deₖˢdt + τwbᵣ_bud + Πₖ_bud - εₖˢ_bud
eₐˢ_resid = @. -deₐˢdt - τwbᵣ_bud + Πₐ_bud - εₐˢ_bud + Rˢ_bud

using Test                              #hide
rms(x) = √(sum(abs2, x) / length(x))    #hide
## The kinetic energy budget closes to 1.7% of its tendency, and the two potential energy budgets to   #hide
## 5.2% and 6.6% of theirs. The last two are looser because the sorted reference state also registers  #hide
## what the centered scheme does to the buoyancy at the grid scale.                                    #hide
@test rms(eₖ_resid)  < 0.04 * rms(deₖdt)    #hide
@test rms(eₐ_resid)  < 0.10 * rms(deₐdt)    #hide
@test rms(e_b_resid) < 0.13 * rms(de_bdt)   #hide
## The residuals of the two potential energy budgets are one error with opposite signs. Their sum is   #hide
## the residual of the total potential energy budget, which closes to 1.3% of its tendency and is 0.29 #hide
## of the smaller of the two. So `∫wbᵣ`, `∫Φ` and the sort are consistent, and what is left is a       #hide
## transfer from the background to the available potential energy that no term describes: the          #hide
## centered scheme changes the distribution of the buoyancy at the grid scale, which exact advection   #hide
## leaves untouched. Over the run the background potential energy rises 4.6% less than the closure     #hide
## accounts for.                                                                                       #hide
eₚ_resid = eₐ_resid .+ e_b_resid                                                      #hide
@test rms(eₚ_resid) < 0.03 * rms(deₐdt .+ de_bdt)                                     #hide
@test rms(eₚ_resid) < 0.6 * min(rms(eₐ_resid), rms(e_b_resid))                        #hide
@test sum(e_b_resid) > 0 > sum(eₐ_resid)                                              #hide
@test sum(e_b_resid) < 0.1 * sum(εₐ_bud .+ Φ_bud)                                     #hide
## The filtered budgets close to 2.0% and 2.5% of their tendencies.                                    #hide
@test rms(eₖˡ_resid) < 0.04 * rms(deₖˡdt)   #hide
@test rms(eₐˡ_resid) < 0.05 * rms(deₐˡdt)   #hide
## ∫Rˡ dV is several times the residual, so the filtered APE budget does not close without it.         #hide
@test rms(Rˡ_bud) > 3 * rms(eₐˡ_resid)      #hide
## The subfilter tendencies are small differences of large terms, so those budgets are measured        #hide
## against the summed magnitude of their terms (measured 0.5% and 2.9%).                               #hide
budget_scale(terms...) = rms(sum(abs.(term) for term in terms))                       #hide
@test rms(eₖˢ_resid) < 0.015 * budget_scale(τwbᵣ_bud, Πₖ_bud, εₖˢ_bud)                #hide
@test rms(eₐˢ_resid) < 0.06 * budget_scale(τwbᵣ_bud, Πₐ_bud, εₐˢ_bud, Rˢ_bud)         #hide
## What the discussion below rests on. The closure dissipates kinetic energy at every time, and the    #hide
## background potential energy only ever rises.                                                        #hide
@test all(εₖ_bud .> 0)                      #hide
@test all(de_bdt .> 0)                      #hide
## Over the run the flow converts kinetic energy into APE, and both cross-scale fluxes are downscale.  #hide
@test sum(wbᵣ_bud) < 0                      #hide
@test sum(Πₖ_bud) > 0                       #hide
@test sum(Πₐ_bud) > 0                       #hide
## Most of the dissipation of either energy happens at the subfilter scales (measured 71% and 68%).    #hide
@test sum(εₖˢ_bud) > sum(εₖˡ_bud) > 0       #hide
@test sum(εₐˢ_bud) > sum(εₐˡ_bud) > 0       #hide
## The APE dissipation peaks while the billow is still laminar, well before the kinetic energy         #hide
## dissipation, which peaks in the turbulence.                                                         #hide
@test t_bud[argmax(εₐ_bud)] < 80 < 100 < t_bud[argmax(εₖ_bud)]                        #hide
## A third of what the closure dissipates comes out of the APE (measured 0.33).                        #hide
mixing_efficiency = sum(εₐ_bud) / (sum(εₐ_bud) + sum(εₖ_bud))                         #hide
@test 0.2 < mixing_efficiency < 0.45;                                                 #hide

# ## Plotting
#
# We build the movie in five rows. The top two hold vertical slices, three panels each: the buoyancy
# `b`, the vortex indicator `Q` and the gradient Richardson number `Ri` in the first row, and the two
# cross-scale fluxes `Πₖ` and `Πₐ` and the APE dissipation rate `εₐ` in the second. The bottom three
# rows hold the kinetic, available potential and background potential energy budgets.

using CairoMakie

set_theme!(Theme(fontsize=18))
fig = Figure(size=(1500, 1750))

n = Observable(1);

# The buoyancy, `Q`, `Ri` and `εₐ` keep color ranges of their own. The two cross-scale fluxes share
# one range, so the kinetic energy and APE fluxes compare directly.

Qlim = 0.2 * (U / h)^2
Πlim = 0.3 * max(maximum(abs, Πₖ_t), maximum(abs, Πₐ_t))
εlim = 0.3 * maximum(abs, εₐ_t)

panels = [(1, 1, b_t,  "buoyancy, b",                    :balance, (-B₀, B₀)),
          (1, 2, Q_t,  "velocity gradient invariant, Q", :inferno, (0, Qlim)),
          (1, 3, Ri_t, "gradient Richardson number, Ri", :bwr,     (-1, 1)),
          (2, 1, Πₖ_t, "cross-scale KE flux, Πₖ",        :balance, (-Πlim, Πlim)),
          (2, 2, Πₐ_t, "cross-scale APE flux, Πₐ",       :balance, (-Πlim, Πlim)),
          (2, 3, εₐ_t, "APE dissipation rate, εₐ",       :balance, (-εlim, εlim))]

for (row, column, series, label, colormap, colorrange) in panels
    ax = Axis(fig[row + 1, 2column - 1]; title=label, xlabel="x [m]", ylabel="z [m]", aspect=DataAspect())
    hm = heatmap!(ax, @lift(series[$n]); colormap, colorrange)
    Colorbar(fig[row + 1, 2column], hm)
end

# Each budget panel shows the negative tendency together with its sources, so that the curves sum to
# the residual.

budget_kwargs = (ylabel = "[m⁵ s⁻³]", xticklabelsvisible = false)

ax_k = Axis(fig[4, 1:6]; title="Kinetic energy budget", budget_kwargs...)
lines!(ax_k, t_bud, -deₖdt,   label="−d(∫eₖ)/dt")
lines!(ax_k, t_bud, wbᵣ_bud,  label="∫wbᵣ dV")
lines!(ax_k, t_bud, -εₖ_bud,  label="−∫εₖ dV")
lines!(ax_k, t_bud, eₖ_resid, label="residual", color=:black, linestyle=:dash)
axislegend(ax_k; position=:lb, labelsize=12, orientation=:horizontal)

ax_a = Axis(fig[5, 1:6]; title="Available potential energy budget", budget_kwargs...)
lines!(ax_a, t_bud, -deₐdt,   label="−d(∫eₐ)/dt")
lines!(ax_a, t_bud, -wbᵣ_bud, label="−∫wbᵣ dV")
lines!(ax_a, t_bud, -εₐ_bud,  label="−∫εₐ dV")
lines!(ax_a, t_bud, eₐ_resid, label="residual", color=:black, linestyle=:dash)
axislegend(ax_a; position=:rb, labelsize=12, orientation=:horizontal)

ax_b = Axis(fig[6, 1:6]; title="Background potential energy budget", xlabel="t / τ", ylabel="[m⁵ s⁻³]")
lines!(ax_b, t_bud, -de_bdt,   label="−d(∫e_b)/dt")
lines!(ax_b, t_bud, εₐ_bud,    label="∫εₐ dV")
lines!(ax_b, t_bud, Φ_bud,     label="∫Φ dV")
lines!(ax_b, t_bud, e_b_resid, label="residual", color=:black, linestyle=:dash)
axislegend(ax_b; position=:rb, labelsize=12, orientation=:horizontal)

# Finally, we mark the time with a vertical line in the budget panels, add a title and record a movie

for ax in (ax_k, ax_a, ax_b)
    vlines!(ax, @lift(times[$n] / τ), color=:black, linestyle=:dot)
end

title = @lift "Kelvin-Helmholtz instability, t = " * string(round(Int, times[$n] / τ)) * " τ"
fig[1, 1:6] = Label(fig, title, fontsize=22, tellwidth=false)

@info "Animating..."
record(fig, filename * ".mp4", 1:length(times), framerate=10) do i
    n[] = i
end
nothing #hide

# ![](kelvin_helmholtz.mp4)
#
# The run goes through three stages. Until about `t = 50τ` the billow rolls up. It takes kinetic energy
# from the shear flow and stores it as APE (`∫wbᵣ dV < 0`), which is the first hump of the top two
# budget panels. The roll-up stretches the buoyancy interfaces into thin braids, where the APE
# dissipation rate concentrates, and `∫εₐ dV` peaks near `t = 60τ`, while the flow is still laminar.
# What is left of the APE is then exchanged back and forth with the kinetic energy. From about
# `t = 100τ` three-dimensional motions break the billow into turbulence, and `∫εₖ dV` grows by an order
# of magnitude before it starts to decay.
#
# The bottom panel shows the mixing. The background potential energy only ever rises, and most of that
# rise is paid for by the APE, at the rate `∫εₐ dV`. The rest is `∫Φ dV`, the work that the closure's
# diffusion does on the reference state itself. Over the run about a third of what the closure
# dissipates comes out of the APE and two thirds out of the kinetic energy, so the ratio
# `∫εₐ / (∫εₐ + ∫εₖ)`, a measure of the mixing efficiency, is about 1/3.
#
# In the three panels the residual (dashed), the sum of the negative tendency and the source terms,
# stays small. The kinetic energy budget closes to about 2% of its tendency and the two potential
# energy budgets to between 5% and 7% of theirs. The residuals of those two are nearly equal and
# opposite, so their sum, the residual of the total potential energy budget, is about 1% of its
# tendency. What remains in each is a transfer from background to available potential energy that no
# term of these budgets describes: the centered advection scheme changes the distribution of the
# buoyancy at the grid scale, which exact advection leaves untouched. Over the run the background
# potential energy rises about 5% less than `∫εₐ dV + ∫Φ dV` accounts for.

# ## Budgets across the filter scale
#
# The filtered and subfilter budgets get a figure of their own, with kinetic energy in the top row and
# APE in the bottom row, the filtered scales on the left and the subfilter scales on the right.

fig_scales = Figure(size=(1500, 800))

ax_kˡ = Axis(fig_scales[1, 1]; title="Filtered kinetic energy budget", ylabel="[m⁵ s⁻³]", xticklabelsvisible=false)
lines!(ax_kˡ, t_bud, -deₖˡdt,   label="−d(∫eₖˡ)/dt")
lines!(ax_kˡ, t_bud, w̄b̄ᵣ_bud,   label="∫w̄b̄ᵣ dV")
lines!(ax_kˡ, t_bud, -Πₖ_bud,   label="−∫Πₖ dV")
lines!(ax_kˡ, t_bud, -εₖˡ_bud,  label="−∫εₖˡ dV")
lines!(ax_kˡ, t_bud, eₖˡ_resid, label="residual", color=:black, linestyle=:dash)

ax_kˢ = Axis(fig_scales[1, 3]; title="Subfilter kinetic energy budget", xticklabelsvisible=false)
lines!(ax_kˢ, t_bud, -deₖˢdt,   label="−d(∫eₖˢ)/dt")
lines!(ax_kˢ, t_bud, τwbᵣ_bud,  label="∫τ(w,bᵣ) dV")
lines!(ax_kˢ, t_bud, Πₖ_bud,    label="∫Πₖ dV")
lines!(ax_kˢ, t_bud, -εₖˢ_bud,  label="−∫εₖˢ dV")
lines!(ax_kˢ, t_bud, eₖˢ_resid, label="residual", color=:black, linestyle=:dash)

ax_aˡ = Axis(fig_scales[2, 1]; title="Filtered available potential energy budget", xlabel="t / τ", ylabel="[m⁵ s⁻³]")
lines!(ax_aˡ, t_bud, -deₐˡdt,   label="−d(∫eₐˡ)/dt")
lines!(ax_aˡ, t_bud, -w̄b̄ᵣ_bud,  label="−∫w̄b̄ᵣ dV")
lines!(ax_aˡ, t_bud, -Πₐ_bud,   label="−∫Πₐ dV")
lines!(ax_aˡ, t_bud, -εₐˡ_bud,  label="−∫εₐˡ dV")
lines!(ax_aˡ, t_bud, Rˡ_bud,    label="∫Rˡ dV")
lines!(ax_aˡ, t_bud, eₐˡ_resid, label="residual", color=:black, linestyle=:dash)

ax_aˢ = Axis(fig_scales[2, 3]; title="Subfilter available potential energy budget", xlabel="t / τ")
lines!(ax_aˢ, t_bud, -deₐˢdt,   label="−d(∫eₐˢ)/dt")
lines!(ax_aˢ, t_bud, -τwbᵣ_bud, label="−∫τ(w,bᵣ) dV")
lines!(ax_aˢ, t_bud, Πₐ_bud,    label="∫Πₐ dV")
lines!(ax_aˢ, t_bud, -εₐˢ_bud,  label="−∫εₐˢ dV")
lines!(ax_aˢ, t_bud, Rˢ_bud,    label="∫Rˢ dV")
lines!(ax_aˢ, t_bud, eₐˢ_resid, label="residual", color=:black, linestyle=:dash)

for (position, ax) in (((1, 2), ax_kˡ), ((1, 4), ax_kˢ), ((2, 2), ax_aˡ), ((2, 4), ax_aˢ))
    Legend(fig_scales[position...], ax; labelsize=12, framevisible=false)
end

fig_scales

# In the turbulent stage the filtered kinetic energy is lost mostly to the cross-scale flux
# (`∫Πₖ dV > 0`), which is several times larger than the dissipation of the filtered flow, `∫εₖˡ dV`.
# The subfilter scales receive that flux and dissipate most of it (`∫εₖˢ dV`), and they turn a smaller
# part into subfilter APE (`∫τ(w,bᵣ) dV < 0`). The flux is downscale, in contrast with the inverse
# cascade of two-dimensional turbulence.
#
# The APE moves downscale as well. `∫Πₐ dV` is positive for most of the run and largest while the
# billow rolls up, before there is any turbulence, since the roll-up alone carries buoyancy variance to
# scales smaller than the filter. As the billow mixes, the reference profile changes and `∫Rˡ dV`
# removes filtered APE, at about a third of the rate `∫εₐˡ dV` when both peak, near `t = 60τ`. The
# full-field reference tendency integrates to zero, so the subfilter scales gain what `∫Rˡ dV` removes.
# Over the run about 70% of the dissipation of either energy happens at the subfilter scales.
#
# The filtered budgets close to between 2% and 3% of their tendencies. The subfilter residuals are the
# full residuals minus the filtered ones, so the subfilter APE budget inherits the residual of the full
# APE budget.
