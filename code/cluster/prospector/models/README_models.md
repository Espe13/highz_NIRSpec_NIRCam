# SED Fitting Experiment Grid

This document enumerates all planned model runs, combining:

- **Data modes (including fiducial = F)**  
- **Star formation histories (SFH)**  
- **fracobrun on/off**  
- **Emission-line scaling on/off**

Photometry-only runs have been removed.  
A total of **36 runs** are defined.

---

## 1. Data Modes

| ID | Photometry | Emission Lines | z_spec | Description |
|----|------------|----------------|--------|-------------|
| F  | ✔ | ✔ | ✔ | Fiducial model |
| D2 | ✔ | ✘ | ✔ | Photometry + z_spec |
| D3 | ✔ | ✔ | ✘ | Photometry + Emission Lines |

---

## 2. SFH Models

| ID | Model |
|----|--------|
| S1 | Rising SFH |
| S2 | Constant SFH |
| S3 | Stochastic SFH |

---

## 3. fracobrun Flag

| ID | fracobrun |
|----|-----------|
| F0 | Off |
| F1 | On  |

---

## 4. Emission Line Scaling

| ID | Eline Scaling |
|----|----------------|
| E0 | Off |
| E1 | On  |

---

# 5. Full Experiment Table  
F-runs first, then D2 and D3.  
A “Done” checklist column is included.

| Run | Data | SFH | fracobrun | Eline Scaling | Done |
|-----|------|-----|-----------|----------------|------|
| R1  | F | S1 | Off | Off | ☐ |
| R2  | F | S1 | Off | On  | ☐ |
| R3  | F | S1 | On  | Off | ☐ |
| R4  | F | S1 | On  | On  | ☐ |
| R5  | F | S2 | Off | Off | ☐ |
| R6  | F | S2 | Off | On  | ☐ |
| R7  | F | S2 | On  | Off | ☐ |
| R8  | F | S2 | On  | On  | ☐ |
| R9  | F | S3 | Off | Off | ☐ |
| R10 | F | S3 | Off | On  | ☐ |
| R11 | F | S3 | On  | Off | ☐ |
| R12 | F | S3 | On  | On  | ☐ |
| R13 | D2 | S1 | Off | Off | ☐ |
| R14 | D2 | S1 | Off | On  | ☐ |
| R15 | D2 | S1 | On  | Off | ☐ |
| R16 | D2 | S1 | On  | On  | ☐ |
| R17 | D2 | S2 | Off | Off | ☐ |
| R18 | D2 | S2 | Off | On  | ☐ |
| R19 | D2 | S2 | On  | Off | ☐ |
| R20 | D2 | S2 | On  | On  | ☐ |
| R21 | D2 | S3 | Off | Off | ☐ |
| R22 | D2 | S3 | Off | On  | ☐ |
| R23 | D2 | S3 | On  | Off | ☐ |
| R24 | D2 | S3 | On  | On  | ☐ |
| R25 | D3 | S1 | Off | Off | ☐ |
| R26 | D3 | S1 | Off | On  | ☐ |
| R27 | D3 | S1 | On  | Off | ☐ |
| R28 | D3 | S1 | On  | On  | ☐ |
| R29 | D3 | S2 | Off | Off | ☐ |
| R30 | D3 | S2 | Off | On  | ☐ |
| R31 | D3 | S2 | On  | Off | ☐ |
| R32 | D3 | S2 | On  | On  | ☐ |
| R33 | D3 | S3 | Off | Off | ☐ |
| R34 | D3 | S3 | Off | On  | ☐ |
| R35 | D3 | S3 | On  | Off | ☐ |
| R36 | D3 | S3 | On  | On  | ☐ |

---

# End of File