<!-- Generated from the installed nki package 0.8.0+44686950052.g5b291982 (signature + docstring): the API entries the AWS reference pages do not carry. -->

### nki.isa.get_nc_sub_version

`nki.isa.get_nc_sub_version()`

Returns the sub-version integer for the current target context.

The sub-version distinguishes silicon revisions within the same
``nc_version`` generation:

* ``0`` — first revision (default)
* ``1`` — second revision

---

### nki.language.average

`nki.language.average(x, y=None, dtype=None)`

A lightweight wrapper for NKI operator constants.

Use for type annotations for NKI operators.

---

### nki.language.full

`nki.language.full(shape, fill_value, dtype, buffer=<MemoryRegion.sbuf: 'sbuf'>, name='')`

Create a new tensor of given shape and dtype on the specified buffer, filled with initial value.

<<experimental>>

:param shape: the shape of the tensor.
:param fill_value: the value to fill the tensor with.
:param dtype: the data type of the tensor.
:param buffer: the specific buffer (ie, sbuf, psum, hbm), defaults to sbuf.
:param name: <<name_tensor>>
:return: a new <<nki_tensor>> allocated on the buffer.

---

### nki.language.is_hbm

`nki.language.is_hbm(buffer)`

Check if buffer is any HBM type.

---

### nki.language.is_on_chip

`nki.language.is_on_chip(buffer)`

Check if buffer is on-chip (SBUF or PSUM).

---

### nki.language.is_psum

`nki.language.is_psum(buffer)`

Check if buffer is PSUM.

---

### nki.language.is_sbuf

`nki.language.is_sbuf(buffer)`

Check if buffer is SBUF.

---

### nki.language.no_reorder

`nki.language.no_reorder()`

Prevent the scheduler from reordering operations in this region.

Use as a context manager (``with nl.no_reorder():``) to guarantee that
operations inside the block execute in program order. Without this
directive, the compiler scheduler is free to reorder independent
operations for better hardware utilization.

Compiled loops (``nl.fori_loop``, ``nl.while_loop``) and an ``nl.if_else``
with a ``NkiScalar`` condition are not supported inside a ``no_reorder``
block. Python loops, an ``nl.fori_loop`` with ``unroll=True``, and an
``nl.if_else`` with a Python ``bool`` or ``int`` condition, which is
resolved during tracing, are allowed.

Examples:

.. nki_example:: integration-tests/tests/kernel/docs/test_nki_nl_no_reorder.py
   :language: python
   :marker: NKI_EXAMPLE_NL_NO_REORDER

---

### nki.language.random_seed

`nki.language.random_seed(seed)`

Set the random seed for random number generation.

Using the same seed will generate the same sequence of random numbers
when used with ``rand()``.

<<experimental>>

:param seed: a [1,1] tensor on SBUF or PSUM with a 32-bit seed value.

Examples:

.. nki_example:: integration-tests/tests/kernel/docs/test_nki_nl_random_seed.py
   :language: python
   :marker: NKI_EXAMPLE_NL_RANDOM_SEED

---

### nki.language.range

`nki.language.range(start, stop=None, step=1)`

Create a sequence for fully unrolled loop iteration.

Create a sequence of numbers for use as loop iterators in NKI, resulting in
a fully unrolled loop. This function is an alias for Python's ``range()``
function. Prefer using ``range()`` directly instead.

.. warning::

    This API is deprecated and will be removed in future releases.

:param start: start value (or stop if ``stop`` is None).
:param stop: stop value (exclusive).
:param step: step size.
:return: an iterator yielding integer values from start to stop.

Examples:

.. nki_example:: integration-tests/tests/kernel/docs/test_nki_nl_affine_range.py
   :language: python
   :marker: NKI_EXAMPLE_NL_AFFINE_RANGE

---

### nki.language.shared_identity_matrix

`nki.language.shared_identity_matrix(n, dtype='uint8', dst: 'NkiTensor | None' = None)`

Create an identity matrix in SBUF with the specified data type.

This function has the same behavior to :doc:`nki.language.shared_constant <nki.language.shared_constant>` but
is preferred if the constant matrix is an identity matrix. The
compiler will reuse all the identity matrices of the same
dtype in the graph to save space.

:param n: the number of rows (and columns) of the returned identity matrix
:param dtype: the data type of the tensor, default to be ``nl.uint8`` (see :ref:`nki-dtype` for more information).
:return: a new <<nki_tensor>> which contains the identity tensor

Examples:

.. nki_example:: integration-tests/tests/kernel/docs/test_nki_nl_shared_identity_matrix.py
   :language: python
   :marker: NKI_EXAMPLE_NL_SHARED_IDENTITY_MATRIX

---
