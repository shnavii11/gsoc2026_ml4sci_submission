# GSoC 2026 ML4Sci — Quantum KAN for HEP Analysis at the LHC
## Applicant Submission

---

## Repository Structure

```
gsoc2026_ml4sci_submission/
├── README.md
├── requirements.txt
├── general_tasks/
│   ├── task1_quantum_computing/
│   │   └── task1.ipynb          # 5-qubit entanglement + SWAP test (PennyLane)
│   ├── task2_classical_gnn/
│   │   ├── task2.ipynb          # EdgeConv + GATv2 on QuarkGluon jets
│   │   └── plots_task2/         # (populated after running the notebook)
│   └── task3_open_task/
│       └── task3.md             # Essay: QML motivation, quantum kernels, QKANs
└── task9_quantum_kan/
    ├── task9.ipynb              # KAN on MNIST + QKAN PennyLane implementation
    ├── test_task9.py            # Standalone script: trains KAN, saves plots
    ├── generate_task9_notebook.py  # nbformat script that generated task9.ipynb
    └── plots_task9/
        ├── kan_training_curves.png
        ├── kan_confusion_matrix.png
        ├── kan_vs_mlp_roc.png
        ├── qkan_circuit.png
        └── spline_functions.png
```

---

## Task Summaries

### Task I — Quantum Computing (PennyLane)
`general_tasks/task1_quantum_computing/task1.ipynb`

Implements two circuits using PennyLane on `default.qubit`:

**Part 1 — 5-Qubit Entanglement Circuit**
- Hadamard on all 5 qubits, followed by a CNOT chain (0→1→2→3→4), a long-range SWAP(0,4), and RX(π/2) on qubit 2.
- Returns and prints the full 32-element statevector; verifies probability normalisation.
- Saves a `qml.draw_mpl` circuit diagram.

**Part 2 — SWAP Test for Fidelity Estimation**
- 5-qubit layout: ancilla (q0), register A (q1, q2), register B (q3, q4).
- State A = H|0⟩ ⊗ RX(π/3)|0⟩; State B = H|0⟩ ⊗ H|0⟩.
- Implements the full SWAP test protocol (H → CSWAP × 2 → H → expval Z).
- Derives fidelity from Z expectation, compares to analytical value.

---

### Task II — Classical GNN for Jet Classification
`general_tasks/task2_classical_gnn/task2.ipynb`

Trains two GNN architectures on the EnergyFlow QuarkGluon jet dataset (200k jets, 14 TeV, pT 500–550 GeV):

**Graph construction:** Top-50 particles by pT, k-NN (k=7) in (η,φ) space, node features (η, φ, log pT), edge features (Δη, Δφ, ΔR, log pT ratio).

**Architecture 1 — EdgeConv (DGCNN-style):** 3 EdgeConv layers [64→128→256] with max aggregation, global mean pooling, MLP head.

**Architecture 2 — GATv2:** 3 GATv2Conv layers [64→128→256] with 4 attention heads, ELU activations, global add pooling.

Both models: Adam optimiser, CosineAnnealingLR, 20 epochs, batch size 512. Evaluation: accuracy, AUC, per-class confusion matrices, ROC comparison.

---

### Task III — Open Task (Essay)
`general_tasks/task3_open_task/task3.md`

~880-word essay covering:
- Motivation for QML in the NISQ era
- Quantum kernel methods and the SWAP test as a kernel primitive
- Expressibility vs. trainability tradeoff and barren plateaus
- Why PennyLane is the right tool for QML/HEP research
- Connection between jet classification and quantum feature maps
- Personal motivation for the Quantum KAN (QKAN) direction

---

### Task IX — Quantum KAN for HEP (Primary Task)
`task9_quantum_kan/task9.ipynb`

**Part A — Classical KAN on MNIST**
- From-scratch `KANLinear` implementing B-spline activations via de Boor recursion (G=5, k=3, cubic splines).
- Full `KANMLP` stack [784→64→32→10] with LayerNorm; grid calibration from quantiles before epoch 1.
- Reference `ReferenceMLP` [784→64→32→10] with ReLU for fair comparison.
- Training: 15 epochs, Adam (lr=1e-3), CosineAnnealingLR, gradient clipping (max norm 1.0).
- Evaluation: confusion matrix, macro-averaged ROC curves, KAN vs. MLP comparison table.
- Plots: training curves, spline visualisation (5 edges from layer 0), confusion matrix, ROC.

**Part B — Quantum KAN (QKAN) Design and PennyLane Implementation**
- Proposes a QKAN layer where each B-spline edge φᵢⱼ(x) is replaced by a PQC: angle encoding (RY(xπ)) followed by RZ → CNOT → RY → RZ ansatz, with ⟨Z⟩ as the quantum edge activation.
- Implements a 4-qubit, 2-output QKAN circuit in PennyLane with `interface="torch"` for gradient-based training.
- Discusses barren plateau mitigation strategies (local cost functions, identity init, layer-by-layer training, parameter sharing).
- Architecture comparison table: classical MLP vs. classical KAN vs. QKAN.

---

## Installation

```bash
pip install -r requirements.txt
```

For PyTorch Geometric scatter/sparse extensions, follow the platform-specific instructions at https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html.

---

## Running the Notebooks

```bash
jupyter notebook
```

Open each notebook and run all cells. Task 2 will download the QuarkGluon dataset (~1.5 GB) to `~/.energyflow` on first run. Task 9 will download MNIST to `~/.cache/mnist`.

To run the standalone KAN training script (Task 9):
```bash
python task9_quantum_kan/test_task9.py
```
This trains the KAN, prints test accuracy (target >95%), and saves all plots to `plots_task9/`.

---

## Hardware Notes

- All notebooks run on CPU. GPU acceleration is automatic if CUDA is available.
- Task 9 KAN training: ~90s on CPU, ~10s on GPU.
- Task 2 GNN training on 200k jets: ~10–30 min on CPU, ~3–5 min on GPU.
- QUICK_MODE=True in task2.ipynb uses 20k jets for a fast smoke-test.

---

## Key Results (expected after execution)

| Task | Metric | Expected |
|------|--------|----------|
| Task I Part 2 | SWAP test fidelity | ~0.75 (analytical match) |
| Task II EdgeConv | Test AUC | ~0.82 |
| Task II GATv2 | Test AUC | ~0.80 |
| Task IX KAN | MNIST Test Accuracy | >95% |
| Task IX KAN | Macro AUC | >0.999 |
