# Fit history-conditioned weights for unchanged GLE components

The four existing GLE components span the selected-history risk for nearly all regional recovery windows. Test whether a shared, small mode adjustment trained only on the frozen training split can improve generated paths while keeping the selector, projector, drift, bath, and component amplitudes fixed.

- [ ] Check that inactive tasks and conditional paths remain identical when mixture priors change, with the same explicit mode and noise.
- [ ] Fit an adjustment over the legal 32-dimensional three-frame state. Use cached hard event frequencies of simulated modes, training-only sequence-cross-fitted selected-geometry risks and a regularizer against the original weights. Update only the three regional task families with improved teacher scores.
- [ ] Package the same measured pair projection with these mode weights. Independently compare all ten tasks against the unadjusted measured parent and locked specialists at identical histories and physical times. Keep the 120-domain confirmation data sealed.
