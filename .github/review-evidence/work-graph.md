# Board and live decision work graph

<!-- witful-work-graph:begin -->

```mermaid
---
config: {"flowchart": {"rankSpacing": 90, "subGraphTitleMargin": {"bottom": 24, "top": 0}}, "layout": "dagre", "theme": "base", "themeVariables": {"edgeLabelBackground": "#F8F9F4", "lineColor": "#647D8B", "primaryTextColor": "#243746"}}
---
flowchart TB
    subgraph nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4["`organization: Lavenvale`"]
        subgraph ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87["`project: Bounce Market`"]
            n7798e1ba861b26677b8d360141a8784b11c2237576216fad36ff3ee7717b6185["branch: study/board-resolution (active#59; active)"]
            n1a31ef0d87309c04ba45f1d42f3fc23cb716991537dd2420de7d951f7769ddcb["review #35;7: Board resolution and live decisions, PR 7 (open#59; review)"]
            nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9["branch: master"]
        end
    end
    n7798e1ba861b26677b8d360141a8784b11c2237576216fad36ff3ee7717b6185 ---|correlates| n1a31ef0d87309c04ba45f1d42f3fc23cb716991537dd2420de7d951f7769ddcb
    n7798e1ba861b26677b8d360141a8784b11c2237576216fad36ff3ee7717b6185 -->|based on| nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9
    click n7798e1ba861b26677b8d360141a8784b11c2237576216fad36ff3ee7717b6185 href "https://github.com/lavenvale/bouncemarket/tree/study/board-resolution" "Open recorded work" _blank
    click n1a31ef0d87309c04ba45f1d42f3fc23cb716991537dd2420de7d951f7769ddcb href "https://github.com/lavenvale/bouncemarket/pull/7" "Open recorded work" _blank
    click nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 href "https://github.com/lavenvale/bouncemarket/tree/master" "Open recorded work" _blank
    classDef work fill:#F8F9F4,stroke:#647D8B,color:#243746
    class n7798e1ba861b26677b8d360141a8784b11c2237576216fad36ff3ee7717b6185 work
    class n1a31ef0d87309c04ba45f1d42f3fc23cb716991537dd2420de7d951f7769ddcb work
    style ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87 fill:#F8F9F4,stroke:#829B85,color:#243746
    style nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4 fill:#F8F9F4,stroke:#829B85,color:#243746
    class nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 work
    linkStyle 0 stroke:#B77E79,color:#243746
    linkStyle 1 stroke:#829B85,color:#243746
```

Containment shows ownership; arrows name recorded relationships.

Associated work:

- [branch: study/board-resolution](https://github.com/lavenvale/bouncemarket/tree/study/board-resolution)
- [review #7: Board resolution and live decisions, PR 7](https://github.com/lavenvale/bouncemarket/pull/7)
- [project: Bounce Market](https://github.com/lavenvale/bouncemarket)
- [organization: Lavenvale](https://github.com/lavenvale)
- [branch: master](https://github.com/lavenvale/bouncemarket/tree/master)

<!-- witful-work-graph:end -->
