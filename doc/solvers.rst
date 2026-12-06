.. _sec-solvers:

*********************
Computational Solvers
*********************

Solvers overview
================

A computational solver models a particular physical phenomenon, for example
heat transport, electrical current, optical gain, or electromagnetic modes.
PLaSK groups solvers into packages such as ``thermal``, ``electrical``,
``gain``, ``optical``, and ``meta``. A solver has its own supported
geometry and mesh types, input parameters, boundary conditions, and
output quantities. **The available numerical methods and their
configuration differ between solvers.**

A simulation can use several solver instances and connect their inputs
and outputs. This allows physical models to exchange data without requiring
them to use a shared numerical implementation. For a list of included solver
implementations, see :ref:`sec-index-solvers`.

Specifying solvers in the XPL file
=================================

Solver instances are declared in the ``<solvers>`` section of an XPL
file. The XML tag identifies the solver category, the ``solver``
attribute selects a solver class, and the ``name`` attribute gives
the instance a name for later reference.

For example, the thermal solver in ``doc/tutorial1.xpl`` is declared
as follows:

.. code-block:: xml

   <solvers>
     <thermal solver="Static2D" name="therm">
       <geometry ref="main"/>
       <mesh ref="default"/>
       <temperature>
         <condition value="300.0" place="bottom"/>
       </temperature>
     </thermal>
   </solvers>

Here ``main`` is the geometry name and ``default`` is the mesh
generator defined elsewhere in the XPL file. The temperature condition
belongs to this particular solver; it is **not** a generic boundary
condition syntax shared by every solver.

For the common declaration attributes, see :ref:`sec-xpl-solvers`.
The solver-specific reference describes the accepted configuration
elements and boundary conditions.

Creating and managing solvers from Python
=========================================

Solver classes are exposed through Python modules that can be imported
when needed. XPL solver declarations create named solver objects that
are available to the control script. In the example above, the script
can refer to the solver as ``therm``.

A provider supplies a result to a receiver. The shipped
``tutorial1.xpl`` connects the thermal and electrical solvers in both
directions:

.. code-block:: xml

   <connects>
     <connect in="electr.inTemperature" out="therm.outTemperature"/>
     <connect in="therm.inHeat" out="electr.outHeat"/>
   </connects>

Equivalent connections may be assigned from Python when the relevant
provider and receiver types are compatible. See
:ref:`sec-xpl-connects` for the XPL syntax.

Running computations
====================

The Python control script explicitly invokes computations. The
``thermal.Static2D`` and ``electrical.Shockley2D`` example uses
``compute()`` on each solver and iterates because temperature and
current flow influence one another.

.. code-block:: python

   verr = electr.compute(1)
   terr = therm.compute(1)

   while terr > therm.maxerr or verr > electr.maxerr:
       verr = electr.compute(6)
       terr = therm.compute(1)

This code is taken from the repository's first tutorial. The meaning
of the returned error values, the iteration counts, and the stopping
criteria are **specific to these solvers**. Do not copy the loop
unchanged to another solver without checking its API.

After calculation, an output provider can be evaluated on a mesh:

.. code-block:: python

   temperature = therm.outTemperature(therm.mesh)
   plot_field(temperature)

For numerical output, plotting and file storage, see
:ref:`sec-results`.

.. _sec-solvers-filters:

Data filters
============

Data filters are configured alongside solvers in the XPL
``<solvers>`` section. They adapt or combine provider data for
use by another part of the model, for example when data must be
associated with a particular geometry object. A filter may itself
provide an output for connection to another receiver.

The accepted filter types and connection notation are documented in
:ref:`sec-xpl-solvers` and :ref:`sec-xpl-connects`. Before adding
a filter, check that its supported geometry, quantity, and dimensionality
match the data being passed through it.
