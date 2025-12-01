# Student Flow Aggregate View - Mermaid Diagram

```mermaid
graph LR
    %% Part I
    I_Start -->|20,240| Dropout1["Dropout"]
    I_Start["Part I Start<br/>21,963"] -->|1,723| I_50["Part I >50%<br/>1,723"]
    I_50 -->|1,508| Dropout1["Dropout"]
    I_50 -->|215| I_Complete["Part I Complete<br/>215"]

    %% Part I to Part II
    I_Complete -->|34| Dropout1["Dropout"]
    I_Complete -->|181| II_Start["Part II Start<br/>3,296"]

    %% Part II
    II_Start -->|2,367| Dropout2["Dropout"]
    II_Start -->|929| II_50["Part II >50%<br/>929"]
    II_50 -->|797| Dropout2["Dropout"]
    II_50 -->|132| II_Complete["Part II Complete<br/>132"]

    %% Part II to Part III
    II_Complete -->|25| Dropout2["Dropout"]
    II_Complete -->|107| III_Start["Part III Start<br/>1,907"]

    %% Part III
    III_Start -->|1,277| Dropout3["Dropout"]
    III_Start -->|630| III_50["Part III >50%<br/>630"]
    III_50 -->|545| Dropout3["Dropout"]
    III_50 -->|85| III_Complete["Part III Complete<br/>85"]

    %% Part III to Part IV
    III_Complete -->|13| Dropout3["Dropout"]
    III_Complete -->|72| IV_Start["Part IV Start<br/>1,305"]

    %% Part IV
    IV_Start -->|837| Dropout4["Dropout"]
    IV_Start -->|468| IV_50["Part IV >50%<br/>468"]
    IV_50 -->|0| IV_Complete["Part IV Complete<br/>0"]
    IV_50 -->|468| Dropout4["Dropout"]

    %% Styling
    classDef partI fill:#1f77b4,stroke:#333,stroke-width:2px,color:#fff
    classDef partII fill:#ff7f0e,stroke:#333,stroke-width:2px,color:#fff
    classDef partIII fill:#2ca02c,stroke:#333,stroke-width:2px,color:#fff
    classDef partIV fill:#d62728,stroke:#333,stroke-width:2px,color:#fff
    classDef dropout fill:#c8c8c8,stroke:#333,stroke-width:1px,color:#333

    class I_Start,I_50,I_Complete partI
    class II_Start,II_50,II_Complete partII
    class III_Start,III_50,III_Complete partIII
    class IV_Start,IV_50,IV_Complete partIV
    class Dropout1,Dropout2,Dropout3,Dropout4 dropout
```

## Key Insights

### Overall Retention

- **Part I**: 21,963 → 215 (0.98% completion rate)
- **Part II**: 3,296 → 132 (4.0% completion rate)
- **Part III**: 1,907 → 85 (4.5% completion rate)
- **Part IV**: 1,305 → 0 (0% completion rate in this cohort)

### Major Dropout Points

1. **Part I Start → >50%**: 20,240 students (92.2% dropout)
2. **Part II Start → >50%**: 2,367 students (71.8% dropout)
3. **Part III Start → >50%**: 1,277 students (67.0% dropout)
4. **Part IV Start → >50%**: 837 students (64.1% dropout)

### Course-to-Course Transitions

- **Part I Complete → Part II Start**: 181 of 215 (84.2% continue)
- **Part II Complete → Part III Start**: 107 of 132 (81.1% continue)
- **Part III Complete → Part IV Start**: 72 of 85 (84.7% continue)
