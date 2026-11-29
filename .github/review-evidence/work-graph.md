# GPU work graph

<!-- witful-work-graph:begin -->

```mermaid
---
config: {"flowchart": {"rankSpacing": 90, "subGraphTitleMargin": {"bottom": 24, "top": 0}}, "layout": "dagre", "theme": "base", "themeVariables": {"edgeLabelBackground": "#F8F9F4", "lineColor": "#647D8B", "primaryTextColor": "#243746"}}
---
flowchart TB
    subgraph nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4["`organization: Lavenvale`"]
        subgraph ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87["`project: Bounce Market`"]
            n1b338ff365687f001986c07ac0afd7fca19ae146b861305bd2d3c674956fa43f["review #35;2: CPU trajectory research, PR 2 (merged#59; done)"]
            na386b7186c17c2e0b9969317f2498c4953d0a8a5a7be694571b733002c2e7a8b["branch: Metal and CUDA runtime (active#59; active)"]
            nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9["branch: master"]
        end
    end
    na386b7186c17c2e0b9969317f2498c4953d0a8a5a7be694571b733002c2e7a8b -->|based on| nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9
    na386b7186c17c2e0b9969317f2498c4953d0a8a5a7be694571b733002c2e7a8b ---|correlates| n1b338ff365687f001986c07ac0afd7fca19ae146b861305bd2d3c674956fa43f
    click n1b338ff365687f001986c07ac0afd7fca19ae146b861305bd2d3c674956fa43f href "https://github.com/lavenvale/bouncemarket/pull/2" "Open recorded work" _blank
    click na386b7186c17c2e0b9969317f2498c4953d0a8a5a7be694571b733002c2e7a8b href "https://github.com/lavenvale/bouncemarket/tree/feat/lavenvale-gpu-runtime" "Open recorded work" _blank
    click nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 href "https://github.com/lavenvale/bouncemarket/tree/master" "Open recorded work" _blank
    classDef work fill:#F8F9F4,stroke:#647D8B,color:#243746
    style ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87 fill:#F8F9F4,stroke:#829B85,color:#243746
    class n1b338ff365687f001986c07ac0afd7fca19ae146b861305bd2d3c674956fa43f work
    class na386b7186c17c2e0b9969317f2498c4953d0a8a5a7be694571b733002c2e7a8b work
    style nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4 fill:#F8F9F4,stroke:#829B85,color:#243746
    class nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 work
    linkStyle 0 stroke:#829B85,color:#243746
    linkStyle 1 stroke:#B77E79,color:#243746
```

Containment shows ownership; arrows name recorded relationships.

Associated work:

- [project: Bounce Market](https://github.com/lavenvale/bouncemarket)
- [review #2: CPU trajectory research, PR 2](https://github.com/lavenvale/bouncemarket/pull/2)
- [branch: Metal and CUDA runtime](https://github.com/lavenvale/bouncemarket/tree/feat/lavenvale-gpu-runtime)
- [organization: Lavenvale](https://github.com/lavenvale)
- [branch: master](https://github.com/lavenvale/bouncemarket/tree/master)

<!-- witful-work-graph:end -->
