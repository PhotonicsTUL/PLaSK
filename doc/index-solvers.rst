.. _sec-index-solvers:

*****************
Available Solvers
*****************

This chapter summarises the solver classes declared by the solver metadata
in the PLaSK source tree (the ``solvers.yml`` files under ``solvers/``).
The class names are intended as an index, not as a substitute for each
solver's configuration and Python API reference. Which solver libraries are
available at runtime depends on the installation and its build options.

The naming convention uses the form ``category.ClassName``.
In general, ``2D`` denotes a two-dimensional Cartesian variant,
``Cyl`` a cylindrical variant, and ``3D`` a three-dimensional variant.
A class name alone does not determine the supported mesh type.

Thermal models
==============

**Stationary heat transport**

* ``thermal.Static2D``
* ``thermal.StaticCyl``
* ``thermal.Static3D``

These classes are declared in
``solvers/thermal/static/solvers.yml``. Their configuration includes
geometry, mesh and supported thermal boundary conditions.

**Time-dependent heat transport**

* ``thermal.Dynamic2D``
* ``thermal.DynamicCyl``
* ``thermal.Dynamic3D``

These are declared in ``solvers/thermal/dynamic/solvers.yml``.
Unlike the static models, they also configure time evolution; the metadata
includes parameters such as an initial temperature and time step.

Electrical models
=================

**Phenomenological junction and conductivity models**

* ``electrical.Shockley2D``
* ``electrical.ShockleyCyl``
* ``electrical.Shockley3D``
* ``electrical.ActiveCond2D``
* ``electrical.ActiveCondCyl``
* ``electrical.ActiveCond3D``

These classes are declared in
``solvers/electrical/shockley/solvers.yml``.
The shipped first tutorial uses ``electrical.Shockley2D``.

**Carrier transport and other electrical models**

* ``electrical.DriftDiffusion2D`` and ``electrical.DriftDiffusionCyl``
* ``electrical.Diffusion2D``, ``electrical.DiffusionCyl``, and
  ``electrical.Diffusion3D``
* ``electrical.Capacitance2D`` and ``electrical.CapacitanceCyl``

The corresponding metadata is in ``solvers/electrical/ddm2d/``,
``solvers/electrical/diffusion/``, and
``solvers/electrical/capacitance/``. The source also contains
``OldDiffusion2D`` and ``OldDiffusionCyl`` declarations; these
legacy variants should not be chosen without checking their
implementation and supported usage.

Gain models
===========

* ``gain.FreeCarrier2D``, ``gain.FreeCarrierCyl``, and
  ``gain.FreeCarrier3D``
* ``gain.WasiakNew2D`` and ``gain.WasiakNewCyl``

Their metadata is provided under ``solvers/gain/freecarrier/`` and
``solvers/gain/wasiak/``. The required parameters and outputs are
model-dependent; use the corresponding solver reference when selecting
a gain model.

Optical models
==============

**Modal solvers**

* ``optical.Fourier2D``
* ``optical.Fourier3D``
* ``optical.BesselCyl``

These are declared in ``solvers/optical/modal/solvers.yml``.

**Effective models**

* ``optical.EffectiveIndex2D``
* ``optical.EffectiveFrequencyCyl``

These are declared in ``solvers/optical/effective/solvers.yml``.
The modal and effective-model approaches differ in their assumptions
and input requirements; their class names should not be treated as
interchangeable.

Coupled and meta-solvers
========================

The ``meta`` category contains higher-level models declared in
``solvers/meta/shockley/solvers.yml``:

* ``meta.ThermoElectric2D``, ``meta.ThermoElectricCyl``,
  and ``meta.ThermoElectric3D``
* ``meta.ThresholdSearchCyl``
* ``meta.ThresholdSearchBesselCyl``
* ``meta.ThresholdSearch2D``
* ``meta.ThresholdSearchFourier2D``

These classes coordinate more than one calculation or provide specialised
search procedures. Check their specific configuration rather than
assuming they use the same interface as a single-physics solver.

Finding configuration details
=============================

The common XPL declaration syntax is described in
:ref:`sec-xpl-solvers`. The generated :ref:`sec-api` reference
documents the Python-facing solver classes. The metadata files named
above are the source of the GUI's solver configuration definitions and
provide a useful cross-check when looking up accepted tags, attributes,
providers and receivers. For a complete coupled example, start with
:ref:`sec-Thermo-electrical-modeling-of-simple-ee-laser`.
