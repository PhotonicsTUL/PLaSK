.. _sec-xpl:

******************
XPL File Reference
******************

:term:`XPL` files follow the :term:`XML` specification. General XML syntax rules therefore apply to XPL files as well. Please refer to the external documentation for information on XML syntax and grammar [#XML-tutorials]_. Details specific to XPL are covered in this chapter.

Every XPL document has a single root element:

.. xml:tag:: <plask>

All input sections must be enclosed between ``<plask>`` and ``</plask>`` tags. Inside there are several sections that can be included in the XPL file: :xml:tag:`<defines>`, :xml:tag:`<materials>`, :xml:tag:`<geometry>`, :xml:tag:`<grids>`, :xml:tag:`<solvers>`, :xml:tag:`<connects>`, and :xml:tag:`<script>`. All sections are optional, but those present must appear in this order. Formal specification of each section is presented below.

A section can instead use the ``external`` attribute to refer to another XPL file. In that case, PLaSK reads that section's content from the specified file.

The root ``<plask>`` element accepts an optional ``loglevel`` attribute to control the verbosity of log messages. The default level is ``"detail"``.

.. toctree::

   xpl/defines
   xpl/materials
   xpl/geometry
   xpl/grids
   xpl/solvers
   xpl/connects
   xpl/script

.. rubric:: Footnotes

.. [#XML-tutorials] Good resources are https://www.w3.org/TR/xml/.
