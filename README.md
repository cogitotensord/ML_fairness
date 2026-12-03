# Algorithmic Fairness Demo

`algorithmic_fairness_demo.py` is a Python cell version of `Algorithmic Fairness Demo.ipynb`. It trains a simple loan-repayment classifier on fictional applicants and compares how approval thresholds affect accuracy and group fairness metrics.

## Run

1. Install Python 3 and the **Python** and **Jupyter** extensions in VS Code.
2. Install the interactive dependencies in your selected Python environment:

   ```bash
   python3 -m pip install ipykernel ipywidgets
   ```

3. Open `algorithmic_fairness_demo.py` in VS Code, select that environment as the kernel, and choose **Run All** or run each `# %%` cell in order.

Use the Interactive Window to view the tables, applicant charts, and sliders. Running the file in a plain terminal does not provide the interactive visual presentation. You can also open the `.ipynb` in Jupyter and run all cells.

## Present the demo

- Begin with the common approval threshold of `0.50`.
- Compare the demographic parity, equal opportunity, and equalized odds presets.
- Move the group sliders and discuss which benefits and errors change.
- Show the separate hand-built example to match the presentation script.

If sliders are unavailable, edit `THRESHOLD_A` and `THRESHOLD_B` and rerun that cell. Change `SEED` near the top and rerun all cells to generate another reproducible population.

All data are synthetic and represent no real demographic groups. The demo illustrates trade-offs; it does not establish which policy is morally best. The `.py` and `.ipynb` files are separate copies, so edits do not automatically sync.
