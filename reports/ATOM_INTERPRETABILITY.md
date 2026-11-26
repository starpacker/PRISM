# Interpreting the frozen atom projection

The support audit covers 798 scorable queries across 48 unseen proteins at 413 K and origin 2 ns using the original architecture and training seed 26112631. Within each task or switch category, queries or query pairs are averaged within each protein before averaging proteins. The statistics describe this checkpoint, temperature, and origin. The selected original universal comparator uses a task-independent selector and encoder.

| Task | Proteins | Queries | Distinct atoms across slots | Mean interslot Jaccard | Operand A | Operand B | Background |
|---|---:|---:|---:|---:|---:|---:|---:|
| radius | 48 | 48 | 10.54 | 0.7432 | — | — | — |
| native_contact | 48 | 48 | 11.83 | 0.6626 | — | — | — |
| block_distance | 48 | 48 | 14.9 | 0.4909 | — | — | — |
| instability | 43 | 43 | 13.6 | 0.554 | — | — | — |
| pair_distance | 48 | 144 | 15.08 | 0.4827 | 0.2148 | 0.006694 | 0.7785 |
| pair_change | 48 | 144 | 19.09 | 0.3616 | 0.4628 | 0.000463 | 0.5367 |
| network_loss | 47 | 119 | 25.46 | 0.118 | 0.5365 | 0.03175 | 0.4318 |
| regional_instability | 44 | 100 | 21.66 | 0.2272 | 0.02494 | 0 | 0.9751 |
| A_first | 37 | 75 | 26.62 | 0.08478 | 0.009096 | 0.2214 | 0.7695 |
| recovery | 23 | 29 | 17.43 | 0.374 | 0.3215 | 0 | 0.6785 |

Jaccard is intersection size divided by union size. The operand fraction counts distinct selected atoms in either local query region. Regional interpretation depends on operand size and topology. The global tasks label the full protein as the operand.

## Support changes on the same protein and observed history

| Query switch | Proteins | Pairs | Union Jaccard | Matched-slot Jaccard | Fraction with changed union |
|---|---:|---:|---:|---:|
| global global | 48 | 273 | 0.4926 | 0.4695 | 0.9757 |
| global local | 48 | 2389 | 0.162 | 0.1257 | 1 |
| local same operator | 48 | 527 | 0.4506 | 0.457 | 0.8556 |
| local different operator | 48 | 3150 | 0.1 | 0.08944 | 0.9986 |

## Paired forecast changes on unseen proteins

Each entry gives the intervention score minus the aligned score and its pointwise 95% cluster-bootstrap interval. Positive values indicate a higher score after the intervention. Swap changes the router prompt and operand mask. Distal replacement changes a qualifying background atom per slot where a matched atom exists. Slot removal empties slot 0. These descriptive changes include queries for which an intervention kept the same atom identities.

| Task | Swap | Distal replacement | Slot 0 removal |
|---|---|---|---|
| radius | -1.508e-05 [-0.0001368, 0.000114] | 0 [0, 0] | -7.158e-05 [-0.0002341, 0.000105] |
| native_contact | 0.0004592 [-0.0001693, 0.001131] | 0 [0, 0] | 0.001393 [0.000519, 0.002245] |
| block_distance | -5.983e-05 [-0.0001413, 2.186e-05] | 0 [0, 0] | -5.528e-05 [-9.5e-05, -1.721e-05] |
| instability | 8.22e-05 [-0.000386, 0.0005946] | 0 [0, 0] | -0.0001075 [-0.000556, 0.0003178] |
| pair_distance | 2.446e-06 [-0.0005248, 0.0005036] | -3.593e-05 [-8.016e-05, 8.437e-06] | 6.372e-06 [-0.0006084, 0.0005953] |
| pair_change | -2.025e-05 [-0.0001759, 0.0001454] | 7.827e-06 [-7.514e-06, 2.74e-05] | -0.0001955 [-0.0004693, 6.808e-05] |
| network_loss | -8.654e-06 [-0.0002119, 0.0001956] | 1.022e-05 [-7.341e-06, 3.035e-05] | -0.0001175 [-0.0002947, 4.822e-05] |
| regional_instability | 2.928e-05 [-7.884e-05, 0.0001373] | 1.703e-05 [-4.34e-05, 0.0001017] | -0.0001993 [-0.0004594, 3.024e-05] |
| A_first | -0.0002144 [-0.0004225, -1.932e-05] | 4.722e-06 [-1.373e-05, 2.235e-05] | 4.618e-05 [-0.0001147, 0.0001972] |
| recovery | -0.0002217 [-0.0006449, 0.0001866] | 2.66e-05 [-3.576e-05, 9.734e-05] | 0.0003203 [-1.117e-05, 0.00066] |

The following counts replay the element- and role-matched distal replacement on the saved support identities and observed coordinates for the 413 K audit. Each query contributes once to the query denominator and once per slot to the slot denominator.

| Task | Changed / audited queries | Changed / audited slots | Fraction of queries changed |
|---|---:|---:|---:|
| radius | 0 / 48 | 0 / 192 | 0 |
| native_contact | 0 / 48 | 0 / 192 | 0 |
| block_distance | 0 / 48 | 0 / 192 | 0 |
| instability | 0 / 43 | 0 / 172 | 0 |
| pair_distance | 134 / 144 | 462 / 576 | 0.9306 |
| pair_change | 117 / 144 | 315 / 576 | 0.8125 |
| network_loss | 91 / 119 | 183 / 476 | 0.7647 |
| regional_instability | 94 / 100 | 288 / 400 | 0.94 |
| A_first | 64 / 75 | 139 / 300 | 0.8533 |
| recovery | 25 / 29 | 77 / 116 | 0.8621 |

## Initial-coordinate sensitivity for 2oudA00

The representative is entry 0 of the frozen unseen-protein manifest, replica 4, 413 K. The first lexicographic training-eligible query identity for each task was chosen from the static topology. Evaluation eligibility and scores did not enter this choice. The only observed coordinates were frames 0, 1 and 2 ns. The model holds all selected atom identities fixed at the evaluation support where available and at the reconstructed CPU support otherwise.

Each row gives the pair within a slot with the largest local change in its two latent coordinates per nm of pair extension. The two atoms move equally in opposite directions along their connecting line at 2 ns. The vector in parentheses gives the two signed partial derivatives. Other pair distances involving these atoms can also change. The named pairs describe the model’s local sensitivity. Establishing a physical pathway would require independent perturbation evidence.

The most frequently selected atoms for this protein, by fraction of audited queries selecting each atom in any slot, were P0:0:ARG:372:HH21 (84%), P0:0:ARG:372:HH22 (84%), P0:0:ARG:372:HH12 (68%), P0:0:PRO:359:HA (63%), P0:0:ARG:372:HE (63%).

| Static query | Slot | Atom pair | Derivative per nm | Norm per nm |
|---|---:|---|---|---:|
| radius | 0 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03013, -0.04946) | 0.05792 |
| radius | 1 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03044, -0.05001) | 0.05854 |
| radius | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.02957, -0.04775) | 0.05616 |
| radius | 3 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03045, -0.04873) | 0.05746 |
| native_contact | 0 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03013, -0.04946) | 0.05792 |
| native_contact | 1 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03044, -0.05001) | 0.05854 |
| native_contact | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.02957, -0.04775) | 0.05616 |
| native_contact | 3 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03045, -0.04873) | 0.05746 |
| block_distance | 0 | P0:0:PRO:359:HB1 / P0:0:ARG:372:HH22 | (-0.02763, -0.04392) | 0.05189 |
| block_distance | 1 | P0:0:PRO:359:HA / P0:0:ARG:372:HH22 | (-0.02427, -0.03551) | 0.04301 |
| block_distance | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.02983, -0.04907) | 0.05743 |
| block_distance | 3 | P0:0:PRO:359:HB1 / P0:0:ARG:372:HH22 | (-0.0274, -0.04292) | 0.05092 |
| instability | 0 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03003, -0.04818) | 0.05677 |
| instability | 1 | P0:0:LEU:360:HB2 / P0:0:ARG:372:HH22 | (-0.0274, -0.04268) | 0.05072 |
| instability | 2 | P0:0:LEU:360:HB2 / P0:0:ARG:372:HH22 | (-0.02902, -0.04986) | 0.0577 |
| instability | 3 | P0:0:LEU:360:HB2 / P0:0:ARG:372:HH22 | (-0.02656, -0.04636) | 0.05343 |
| pair_distance/19-23 | 0 | P0:0:PRO:359:HB1 / P0:0:ARG:372:HH22 | (-0.02763, -0.04392) | 0.05189 |
| pair_distance/19-23 | 1 | P0:0:LEU:358:HN / P0:0:ARG:372:HH21 | (-0.019, -0.02613) | 0.03231 |
| pair_distance/19-23 | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.02983, -0.04907) | 0.05743 |
| pair_distance/19-23 | 3 | P0:0:PRO:359:HA / P0:0:ARG:372:HH22 | (-0.02145, -0.03461) | 0.04072 |
| pair_change/19-23 | 0 | P0:0:GLU:334:HB1 / P0:0:LYS:371:HZ2 | (-0.0185, -0.02682) | 0.03258 |
| pair_change/19-23 | 1 | P0:0:GLU:334:HN / P0:0:GLU:334:HG1 | (-0.01694, -0.02701) | 0.03188 |
| pair_change/19-23 | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.01953, -0.02907) | 0.03502 |
| pair_change/19-23 | 3 | P0:0:GLU:334:HB2 / P0:0:GLU:334:O | (-0.02277, -0.03853) | 0.04476 |
| network_loss/16-23_88-95 | 0 | P0:0:GLN:338:HN / P0:0:GLN:338:HB1 | (-0.0179, -0.02693) | 0.03233 |
| network_loss/16-23_88-95 | 1 | P0:0:LEU:331:CB / P0:0:MET:452:CE | (-0.007537, -0.01646) | 0.0181 |
| network_loss/16-23_88-95 | 2 | P0:0:LEU:360:HD12 / P0:0:ARG:372:HH22 | (-0.02029, -0.02978) | 0.03603 |
| network_loss/16-23_88-95 | 3 | P0:0:LEU:331:CD1 / P0:0:ASN:333:C | (-0.02962, -0.05564) | 0.06303 |
| regional_instability/E33-38 | 0 | P0:0:ASN:463:ND2 / P0:0:HSD:491:CAT | (-0.01118, -0.02304) | 0.02561 |
| regional_instability/E33-38 | 1 | P0:0:LEU:456:CB / P0:0:GLU:459:CD | (-0.02702, -0.0568) | 0.0629 |
| regional_instability/E33-38 | 2 | P0:0:LEU:405:CG / P0:0:THR:467:CG2 | (-0.01008, -0.01817) | 0.02078 |
| regional_instability/E33-38 | 3 | P0:0:LEU:456:CG / P0:0:GLU:459:CD | (-0.02668, -0.05406) | 0.06028 |
| A_first/E33-38_H134-149 | 0 | P0:0:GLN:454:N / P0:0:GLU:459:OE2 | (-0.01618, -0.02162) | 0.02701 |
| A_first/E33-38_H134-149 | 1 | P0:0:LEU:456:CG / P0:0:GLU:459:CD | (-0.01436, -0.02814) | 0.03159 |
| A_first/E33-38_H134-149 | 2 | P0:0:THR:355:OG1 / P0:0:LEU:360:HB2 | (-0.01379, -0.01769) | 0.02243 |
| A_first/E33-38_H134-149 | 3 | P0:0:LEU:456:CD1 / P0:0:GLU:459:OE2 | (-0.02566, -0.04611) | 0.05277 |
| recovery/H134-149 | 0 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03013, -0.04946) | 0.05792 |
| recovery/H134-149 | 1 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03044, -0.05001) | 0.05854 |
| recovery/H134-149 | 2 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.02989, -0.04942) | 0.05775 |
| recovery/H134-149 | 3 | P0:0:ARG:372:HD2 / P0:0:ARG:372:HH22 | (-0.03038, -0.04973) | 0.05828 |

The machine-readable audit includes all selected atom frequencies by protein, operator-pair and slot-pair overlaps, the clamped coordinates for every representative slot, central finite differences with a 0.001 nm step, and individual atom sensitivity norms for the most responsive atom in the union of selected supports. [Interpretability data](../results/atom_alignment/interpretability.json).
