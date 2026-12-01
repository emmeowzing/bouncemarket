# Live betting validation work graph

<!-- witful-work-graph:begin -->

```mermaid
---
config: {"flowchart": {"rankSpacing": 90, "subGraphTitleMargin": {"bottom": 24, "top": 0}}, "layout": "dagre", "theme": "base", "themeVariables": {"edgeLabelBackground": "#F8F9F4", "lineColor": "#647D8B", "primaryTextColor": "#243746"}}
---
flowchart TB
    subgraph nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4["`organization: Lavenvale`"]
        subgraph ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87["`project: Bounce Market`"]
            n050d7a04fd0f9a24c9fa9d29c3dc37b58c1a6ee7d70085fd54b145d1c53d0739["branch: fix/live-bet-yield (active#59; active)"]
            ned5fc917a097e89b4ab40dadfb06a6e8023b5559c0d9013ee3837c5d252f0c76["review #35;8: Live betting yield, PR 8 (open#59; review)"]
            nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9["branch: master"]
        end
    end
    n050d7a04fd0f9a24c9fa9d29c3dc37b58c1a6ee7d70085fd54b145d1c53d0739 ---|correlates| ned5fc917a097e89b4ab40dadfb06a6e8023b5559c0d9013ee3837c5d252f0c76
    n050d7a04fd0f9a24c9fa9d29c3dc37b58c1a6ee7d70085fd54b145d1c53d0739 -->|based on| nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9
    click n050d7a04fd0f9a24c9fa9d29c3dc37b58c1a6ee7d70085fd54b145d1c53d0739 href "https://github.com/lavenvale/bouncemarket/tree/fix/live-bet-yield" "Open recorded work" _blank
    click ned5fc917a097e89b4ab40dadfb06a6e8023b5559c0d9013ee3837c5d252f0c76 href "https://github.com/lavenvale/bouncemarket/pull/8" "Open recorded work" _blank
    click nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 href "https://github.com/lavenvale/bouncemarket/tree/master" "Open recorded work" _blank
    classDef work fill:#F8F9F4,stroke:#647D8B,color:#243746
    style ne8423c345eda1541cc801b8b69a629b7eb799e209ad254c6fcbb7cfdf8f22b87 fill:#F8F9F4,stroke:#829B85,color:#243746
    style nbd248f2e8c6818e61a1877ab0e10dd320df466541afa10be97301f709d9cbcb4 fill:#F8F9F4,stroke:#829B85,color:#243746
    class n050d7a04fd0f9a24c9fa9d29c3dc37b58c1a6ee7d70085fd54b145d1c53d0739 work
    class ned5fc917a097e89b4ab40dadfb06a6e8023b5559c0d9013ee3837c5d252f0c76 work
    class nfc613b4dfd6736a7bd268c8a0e74ed0d1c04a959f59dd74ef2874983fd443fc9 work
    linkStyle 0 stroke:#B77E79,color:#243746
    linkStyle 1 stroke:#829B85,color:#243746
```

Containment shows ownership; arrows name recorded relationships.

Associated work:

- [project: Bounce Market](https://github.com/lavenvale/bouncemarket)
- [organization: Lavenvale](https://github.com/lavenvale)
- [branch: fix/live-bet-yield](https://github.com/lavenvale/bouncemarket/tree/fix/live-bet-yield)
- [review #8: Live betting yield, PR 8](https://github.com/lavenvale/bouncemarket/pull/8)
- [branch: master](https://github.com/lavenvale/bouncemarket/tree/master)

<!-- witful-work-graph:end -->
