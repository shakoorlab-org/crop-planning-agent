# Crop-planning agent

An AI agent that plans one dryland field for one season. For each field it gives a yield outlook, a nitrogen rate, and the share of that nitrogen to hold back for a mid-season check. It runs on a small field computer with the Python standard library only (Python 3.6 or later), and it can consult a language model served by [Ollama](https://ollama.com), either on the device or on a server.

The agent keeps deciding when the server is out of reach. Its plans have not been applied to a real field.

## How it decides

Authority is split between parts that can be checked and a part that cannot, following the design of Mimir (Liu et al., arXiv:2610.02038), moved from a daily clock to a season clock.

1. A soil-water model scores any plan against 15 past weather years.
2. A search over every allowed plan picks the plan, and a gate clamps it to fixed limits. The search uses no language model.
3. A language model may propose a plan and revise it up to three times. Its proposals are scored and logged beside the searched plan. A proposal replaces the searched plan only if it is cheaper by at least half a cent per acre.
4. Every decision goes into a hash-chained log with all of its inputs, so an edit to any past record is detected.

The language model cannot change the water model, the limits, or the scoring rule. If the model is unreachable or returns something unreadable, the plan is the same, because the search does not depend on it.

## Quick start

```sh
python3 -m unittest discover -s tests          # 25 unit tests
python3 -m season_agent selftest               # one decision end to end
python3 -m season_agent demo --no-llm          # all demo fields, search only
python3 -m season_agent plan --field demo/fields/garden_city_sorghum.json
python3 -m season_agent midseason --field demo/fields/garden_city_sorghum_midseason.json --date 2025-07-15
python3 -m season_agent verify-log             # check the hash chain of the decision log
python3 -m season_agent status
```

Decisions are written to `state/`, which is not tracked.

## Using a language model

Copy `config.example.json` to `config.json` and set `url` and `model` to a model that your Ollama server holds. With no model named, the agent uses the search alone. Endpoints are tried in order, and the first one that answers is used.

To serve a model from another machine, run Ollama on that machine's loopback address and put the gateway in front of it:

```sh
python3 deploy/llm_gateway.py TOKEN_FILE PORT MODEL_NAME
```

The gateway checks a bearer token and forwards only two calls: the model list and a chat request for an allowed model. Keep the token file outside the repository and point `token_file` in `config.json` at it.

## Parameters and weather

`params/model.json` holds **example values** so that the demo runs. The yield response, nitrogen credit and limits in it are illustrative and were not fitted to any data set. Fit them to your own records before you use the agent for a real field. Crop coefficients, stage shares and depletion fractions follow FAO-56. Nitrogen per bushel follows the older form of the Kansas State MF2586 rule. Prices are placeholders.

`data/` holds daily precipitation and grass reference evapotranspiration from gridMET (Abatzoglou, International Journal of Climatology 33:121–131, 2013) on a 0.25-degree grid from about 31.5 to 41.5 °N and 94 to 104.5 °W: a 2005 to 2019 climatology and the 2024 and 2025 seasons. Use `--weather-csv` to supply weather for a field outside that box.

## Running on a field computer

- `deploy/deploy_to_device.sh user@host` copies the runtime over SSH and runs the tests on the device.
- `deploy/jetson_search_timing.py` times each part of a decision on the device.
- `deploy/jetson_search_energy.py` and `deploy/jetson_sampler.sh` measure energy per decision on an NVIDIA Jetson Nano.
- `deploy/jetson_fallback_test.py` loops decisions against a server while you stop it, to show the fall-back.

## Limits

This is a research prototype, not agronomic advice. The cost rule assumes that the mid-season check sees the season's yield. A yield forecast is labelled a rough guide unless the parameter file marks it as having passed a held-out test.

## License

Apache-2.0. See [LICENSE](LICENSE).

Shakoor Lab, Donald Danforth Plant Science Center.
