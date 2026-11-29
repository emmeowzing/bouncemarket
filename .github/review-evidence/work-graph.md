# Python 3.15 compatibility work graph

<!-- witful-work-graph:begin -->

```mermaid
---
config: {"flowchart": {"rankSpacing": 90, "subGraphTitleMargin": {"bottom": 24, "top": 0}}, "layout": "dagre", "theme": "base", "themeVariables": {"edgeLabelBackground": "#F8F9F4", "lineColor": "#647D8B", "primaryTextColor": "#243746"}}
---
flowchart TB
    subgraph nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4["`organization: Lavenvale`"]
        subgraph ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87["`project: Bounce Market`"]
            n56b3cb6cacf16aa1b93213ff7329ee0aabf858ab974c33ac6e6c517b7b5714dc["review #35;3: Metal and CUDA runtime, PR 3 (merged#59; done)"]
            nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9["branch: master"]
            n185053842a18a35c95a1fb3b3ec197287ac1b102981c60c5142a10fd882afde4["branch: Python 3.15 patch releases (active#59; active)"]
        end
    end
    n185053842a18a35c95a1fb3b3ec197287ac1b102981c60c5142a10fd882afde4 -->|based on| nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9
    n185053842a18a35c95a1fb3b3ec197287ac1b102981c60c5142a10fd882afde4 ---|correlates| n56b3cb6cacf16aa1b93213ff7329ee0aabf858ab974c33ac6e6c517b7b5714dc
    click n56b3cb6cacf16aa1b93213ff7329ee0aabf858ab974c33ac6e6c517b7b5714dc href "https://github.com/lavenvale/bouncemarket/pull/3" "Open recorded work" _blank
    click nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 href "https://github.com/lavenvale/bouncemarket/tree/master" "Open recorded work" _blank
    click n185053842a18a35c95a1fb3b3ec197287ac1b102981c60c5142a10fd882afde4 href "https://github.com/lavenvale/bouncemarket/tree/fix/python315-patch-support" "Open recorded work" _blank
    classDef work fill:#F8F9F4,stroke:#647D8B,color:#243746
    style ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87 fill:#F8F9F4,stroke:#829B85,color:#243746
    class n56b3cb6cacf16aa1b93213ff7329ee0aabf858ab974c33ac6e6c517b7b5714dc work
    style nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4 fill:#F8F9F4,stroke:#829B85,color:#243746
    class nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 work
    class n185053842a18a35c95a1fb3b3ec197287ac1b102981c60c5142a10fd882afde4 work
    linkStyle 0 stroke:#829B85,color:#243746
    linkStyle 1 stroke:#B77E79,color:#243746
```

Containment shows ownership; arrows name recorded relationships.

Associated work:

- [project: Bounce Market](https://github.com/lavenvale/bouncemarket)
- [review #3: Metal and CUDA runtime, PR 3](https://github.com/lavenvale/bouncemarket/pull/3)
- [organization: Lavenvale](https://github.com/lavenvale)
- [branch: master](https://github.com/lavenvale/bouncemarket/tree/master)
- [branch: Python 3.15 patch releases](https://github.com/lavenvale/bouncemarket/tree/fix/python315-patch-support)

<!-- witful-work-graph:end -->
