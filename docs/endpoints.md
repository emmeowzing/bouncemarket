# Observed game endpoints

I inspected the public game, share page, and their JavaScript on 2026-11-27 (America/New_York).
This inventories every route linked or called by those frontends. It does not enumerate unlinked server routes.
The game exposes no versioned API contract or official client SDK in those sources.

The origin is configurable through `--base-url`; the public instance used for these observations is
[bouncemarket.minhanhday.com](https://bouncemarket.minhanhday.com/).
`{share_id}` below means an already known public replay-card identifier. No player identifiers appear in this document.

## Read endpoints

| Method and path             | Inputs and response                                                                                                      | Access and effects                                                                                                          | Observed evidence                                                                                 |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `GET /`                     | HTML game page with inline client code.                                                                                  | Public. Its browser code creates and remembers a random `localStorage.playerId` when none exists.                           | HTTP 200.                                                                                         |
| `GET /board`                | JSON board dimensions, ball/pin radii, pin centers, launch/bucket geometry, and countdown.                               | Public; no player input.                                                                                                    | HTTP 200; schema validation and live geometry read passed.                                        |
| `GET /events?player={uuid}` | SSE events named `game`, `me`, `leaderboard`, and `card`, plus heartbeats. `game` contains public market/motion updates. | Requires a player UUID. A new UUID establishes a distinct guest context; the stream also sends that guest's private fields. | Generated UUID accepted; three complete live drops captured. Omitting `player` returned HTTP 400. |
| `GET /r/{share_id}`         | Public HTML card with `script#record` JSON containing the result and frame count, among other card fields.               | Anyone with the public link can read the card. The importer retains only motion/settlement evidence.                        | Known public card returned HTTP 200 and matching metadata.                                        |
| `GET /r/{share_id}/replay`  | JSON object containing `path`, an ordered list of `[x, y]` positions.                                                    | Public replay for a known card.                                                                                             | HTTP 200; one 762-frame path imported and validated against its published result.                 |
| `GET /r/{share_id}.png`     | PNG rendering of the share card.                                                                                         | Public; can include card/player presentation. It is excluded from training imports.                                         | HTTP 200, `image/png`.                                                                            |

The frontend uses 60 frames/second. Stream positions can run ahead of the announced `frame`;
`first_position` binds a received buffer to its frame indices. Live inference admits only frames at or before the current server cutoff.
Public capture and `watch` discard `me`, `leaderboard`, and `card` payloads before capture or logging.
`auto-bet` explicitly projects only numerical account metrics from `me` and accepted `/buy` responses: `points`, integer `shares.left`
and `shares.right`, current-round `spent` and signed previous-round `last_won`. The public client uses those fields for cash and net
results. Their numerical wire types were checked through one bounded read-only stream on 2026-11-29 without retaining a private
payload or submitting an order. Names, bearer identifiers and other private fields are discarded. Malformed optional account data
does not undo an already confirmed order acceptance. See [session metrics](research.md#live-session-metrics-and-plots) for storage
and the distinction between account cash changes and attributed bot returns.

The username and UUID have separate roles. A public display name does not retrieve an existing bearer UUID.
The configurable generated observer derives a new UUID from an origin, normalized username, and secret salt.
It does not claim or rename an existing named account.

## Player action endpoints

These routes were observed in the frontend. Live mutations require an explicitly selected player-action workflow.

| Method and path    | JSON inputs observed                                                     | Effect                                                                                                           | CLI support                                                                                                    |
| ------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `POST /buy`        | `player`, `side` (`left` or `right`), `frame` (displayed frame or null). | Buys one share using game points at the execution price.                                                         | Explicit `buy`, prompted `play` or bounded `auto-bet`. No automatic retry.                                     |
| `POST /reset`      | `player`                                                                 | Resets the player's game state/points.                                                                           | Not implemented.                                                                                               |
| `POST /name`       | `player`, `name`                                                         | Claims or changes a display name when the server permits it.                                                     | `auto-bet --fresh-player` or `--live-learn` claims a new random benchmark name once, after encrypted recovery. |
| `POST /card/clear` | `player`                                                                 | Clears the player's current best-card selection. The frontend states that previously shared links remain usable. | Not implemented.                                                                                               |

The player UUID functions as a bearer identifier for this observed protocol. Keep it and its derivation salt out of source,
fixtures, diagnostics, command arguments, and captures. A lost order response leaves an unknown outcome.

On 2026-11-29, the [published purchase handler](https://bouncemarket.minhanhday.com/game.js) still submitted one share with `player`,
`side` and `frame`. Its comments specify that `frame` is retained for analysis rather than locking the price. No quantity or limit-price
field appears in that handler. `auto-bet` therefore buys one share per qualified fresh frame and applies `--max-share-price` to the
observed quote. This does not assert an execution-price ceiling. The inspected `game.js` SHA-256 was
`e5d9b2513b5875a4d4725095f3dd8cf8d70c0d9fe77439258120d0ae26c8e34d`.

## Static frontend resources

All four resources returned HTTP 200 without player input.

| Path         | Purpose                                                       | Observed SHA-256                                                   |
| ------------ | ------------------------------------------------------------- | ------------------------------------------------------------------ |
| `/board.js`  | Shared board drawing.                                         | `cdae026688e4844583f70a4af039714782cf40b767358fba16c05348005de8f2` |
| `/card.js`   | Card rendering, sharing, and the public PNG route.            | `82ea22bea8d729f47ff0bc74fa005e44c9c7856f1dd2c02e0d3345d820c8b9e9` |
| `/replay.js` | Share-page playback using board geometry and the replay path. | `e7576e5a1e16c416c0c796731fc8c482e0bf8df86680692734bbe8a33e6abd8b` |
| `/card.css`  | Shared card styling.                                          | `c7be8aca5110a0ce765996c0a087dd6252920d85869b393f3ca2bbf4f1f71e18` |

The inspected game HTML digest was `c1ea2b0243db77f735ef6309faedc639f794949fe9b96832f2218909f680432c`.
The favicon is an inline data URI, so the inspected page does not require a favicon endpoint.
These digests identify the observed sources; they are not a promise that the service will keep these bytes or routes unchanged.

## Historical coverage

The inspected frontend exposes replay retrieval by known public share ID. It does not expose a history-list or all-drops endpoint.
`import-history` therefore accepts an explicit replay list rather than inventing an index or treating private card events as public discovery.
A share card is selected because someone shared or retained it, so its sample can be biased toward profitable or unusual rounds.

The replay frontend fetches the current `/board` alongside historical motion. The protocol does not provide the board revision
used at the original drop or historical receipt timestamps. Imports preserve these limits instead of inventing old geometry or latency.

Use [trajectory research](research.md) for import, mixed-source training, online testing, and optional endpoint-derived studies.
