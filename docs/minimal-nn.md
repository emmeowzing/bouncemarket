# Minimal neural networks in separate roles

This offline follow-up separates standalone trajectory classification from local contact correction. It reuses the 80 retained
real drops and original 45 training, 15 validation and 20 outer-test assignments from the [necessity study](nn-necessity.md).
Those outer outcomes were examined previously, so this comparison is exploratory. It collects no live data and changes no
packaged default.

## Standalone classifier

The primary classifier uses only horizontal and vertical position. One hidden tanh neuron and one binary logit give five
learned parameters. Separate velocity and acceleration feature controls have seven and nine parameters. Each model uses
causal features without physics rollout, collision labels or contact corrections. A one-parameter development base rate is
the non-neural control.

Its fitting objective is [binary cross-entropy](model-objectives.md#outcome-nn-fitting-binary-cross-entropy); held-out
Brier scores guide the feature comparison. The objective reference defines the equations, symbols and observation units.

Inner models fit the original 45 training drops and are compared on the 15 validation drops. Final models refit the 60
development drops. Settings and portable final weights are saved before the 20 outer-test drops are evaluated. The validation
preference is retained, while the five-parameter position model remains the declared primary comparison. Fixed cutoffs are
1, 2, 3 and 4 seconds, with 3 seconds primary. All methods use the same retained pre-close cohort at each cutoff; missing and
already closed observations remain in the report. Three test examples are selected before examining their scores.

## Contact correction

The independent contact track uses a shared 2-1-1 ReLU network with five learned parameters. Its only inputs are incoming
normal speed and absolute tangent speed. It modifies bounded normal restitution, without pin identity, global position,
timestep features or material splitting. Published zero-weight physics and one shared scalar correction remain controls.
Contacts inherit whole-drop partitions, and each drop receives equal aggregate fitting and scoring weight.

The measured outcome is outgoing-normal-speed MSE on admitted outer-test contacts. A local fit improvement does not establish
better end-to-end trajectory classification, timely market decisions or trading returns.

The [legacy contact objective](model-objectives.md#legacy-contact-nn-normalized-normal-speed-error) distinguishes the
dimensionless speed-normalized fitting loss from reported normal-speed MSE in physical units.

## Run and replay

From the repository root with the locked development environment installed:

```bash
poetry run bouncemarket minimal-study \
  --source-report studies/nn-necessity/data/necessity-report.json \
  --output build/minimal-nn --epochs 200 --seed 7 \
  --times 1 2 3 4 --primary-seconds 3 --bootstrap-samples 1000 --quantization 0.1
```

The command logs material stages to stderr and prints its conclusion as JSON. The new output includes a pre-fit specification,
pre-test weight freeze, final and inner-validation weights, the typed report, probability traces and both tracks' figures.
Original record and canonical-motion digests bind the source; a source change during execution invalidates the result.

Replay uses the stored numerical evidence without fitting:

```bash
poetry run bouncemarket minimal-study \
  --report studies/minimal-nn/data/minimal-report.json \
  --output build/minimal-replay
```

Black score bars and shaded score curves are pointwise 95% independent-drop sampling intervals. Green ranges show conditional
coordinate-rounding sensitivity. Gray probability bands estimate retrospective held-out cohort frequency with the plotted
drop excluded. The [uncertainty guide](uncertainty.md) defines the assumptions and missing-evidence behavior.
The [retained results](../studies/minimal-nn/README.md) give actual scores and complete source receipts.
