Installation
============

Use Python 3.13 or later. The package manager resolves NumPy, SciPy and
scikit-learn from the distribution metadata.

.. code-block:: bash

   python -m pip install optimal-classification-cutoffs
   python -c "import optimal_cutoffs as oc; print(oc.__version__)"

For a development checkout, install the groups you need with uv.

.. code-block:: bash

   git clone https://github.com/finite-sample/optimal-classification-cutoffs.git
   cd optimal-classification-cutoffs
   uv sync --locked --group dev --group docs
   uv run pytest tests

The optional groups ``performance`` and ``examples`` belong to the source
checkout. Add them with ``--group performance`` or ``--group examples``.
