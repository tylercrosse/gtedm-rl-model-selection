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
    IV_50 -->|391| Dropout4["Dropout"]
    IV_50 -->|77| IV_Complete["Part IV Complete<br/>77"]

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
- **Part IV**: 1,305 → 77 (5.8% completion rate in this cohort)

### Major Dropout Points

1. **Part I Start → >50%**: 20,240 students (92.2% dropout)
2. **Part II Start → >50%**: 2,367 students (71.8% dropout)
3. **Part III Start → >50%**: 1,277 students (67.0% dropout)
4. **Part IV Start → >50%**: 837 students (64.1% dropout)

### Course-to-Course Transitions

- **Part I Complete → Part II Start**: 181 of 215 (84.2% continue)
- **Part II Complete → Part III Start**: 107 of 132 (81.1% continue)
- **Part III Complete → Part IV Start**: 72 of 85 (84.7% continue)

---

## Detailed Student Flow (All Milestones)

This diagram includes **25%** and **75%** milestones for a granular view of
attrition.

```mermaid
graph TD
    %% Part I
    I_Start -->|18,327| Drop_I1["Dropout"]
    I_Start["Part I Start<br/>21,963"] -->|3,636| I_25["Part I >25%<br/>3,636"]

    I_25 -->|1,913| Drop_I2["Dropout"]
    I_25 -->|1,723| I_50["Part I >50%<br/>1,723"]

    I_50 -->|1,064| Drop_I3["Dropout"]
    I_50 -->|659| I_75["Part I >75%<br/>659"]

    I_75 -->|444| Drop_I4["Dropout"]
    I_75 -->|215| I_Comp["Part I Complete<br/>215"]

    %% Transition I -> II
    I_Comp -->|34| Drop_Trans1["Dropout"]
    I_Comp -->|181| II_Start["Part II Start<br/>3,296"]

    %% Part II
    II_Start -->|1,580| Drop_II1["Dropout"]
    II_Start -->|1,716| II_25["Part II >25%<br/>1,716"]

    II_25 -->|787| Drop_II2["Dropout"]
    II_25 -->|929| II_50["Part II >50%<br/>929"]

    II_50 -->|589| Drop_II3["Dropout"]
    II_50 -->|340| II_75["Part II >75%<br/>340"]

    II_75 -->|208| Drop_II4["Dropout"]
    II_75 -->|132| II_Comp["Part II Complete<br/>132"]

    %% Transition II -> III
    II_Comp -->|25| Drop_Trans2["Dropout"]
    II_Comp -->|107| III_Start["Part III Start<br/>1,907"]

    %% Part III
    III_Start -->|816| Drop_III1["Dropout"]
    III_Start -->|1,091| III_25["Part III >25%<br/>1,091"]

    III_25 -->|461| Drop_III2["Dropout"]
    III_25 -->|630| III_50["Part III >50%<br/>630"]

    III_50 -->|390| Drop_III3["Dropout"]
    III_50 -->|240| III_75["Part III >75%<br/>240"]

    III_75 -->|155| Drop_III4["Dropout"]
    III_75 -->|85| III_Comp["Part III Complete<br/>85"]

    %% Transition III -> IV
    III_Comp -->|13| Drop_Trans3["Dropout"]
    III_Comp -->|72| IV_Start["Part IV Start<br/>1,305"]

    %% Part IV
    IV_Start -->|546| Drop_IV1["Dropout"]
    IV_Start -->|759| IV_25["Part IV >25%<br/>759"]

    IV_25 -->|291| Drop_IV2["Dropout"]
    IV_25 -->|468| IV_50["Part IV >50%<br/>468"]

    IV_50 -->|293| Drop_IV3["Dropout"]
    IV_50 -->|175| IV_75["Part IV >75%<br/>175"]

    IV_75 -->|98| Drop_IV4["Dropout"]
    IV_75 -->|77| IV_Comp["Part IV Complete<br/>77"]

    %% Styling
    classDef partI fill:#1f77b4,stroke:#333,stroke-width:2px,color:#fff
    classDef partII fill:#ff7f0e,stroke:#333,stroke-width:2px,color:#fff
    classDef partIII fill:#2ca02c,stroke:#333,stroke-width:2px,color:#fff
    classDef partIV fill:#d62728,stroke:#333,stroke-width:2px,color:#fff
    classDef dropout fill:#c8c8c8,stroke:#333,stroke-width:1px,color:#333

    class I_Start,I_25,I_50,I_75,I_Comp partI
    class II_Start,II_25,II_50,II_75,II_Comp partII
    class III_Start,III_25,III_50,III_75,III_Comp partIII
    class IV_Start,IV_25,IV_50,IV_75,IV_Comp partIV
    class Drop_I1,Drop_I2,Drop_I3,Drop_I4,Drop_II1,Drop_II2,Drop_II3,Drop_II4,Drop_III1,Drop_III2,Drop_III3,Drop_III4,Drop_IV1,Drop_IV2,Drop_IV3,Drop_IV4,Drop_Trans1,Drop_Trans2,Drop_Trans3 dropout
```
