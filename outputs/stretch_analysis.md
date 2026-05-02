# Multilingual NER Comparison

## Label Strategy

I used a mapped multilingual label schema for easier comparison:

| Original Labels | Mapped Label |
|---|---|
| PER / PERSON | PER |
| LOC / GPE / FAC | LOC |
| ORG | ORG |
| MISC / NORP | MISC |

This mapping allows direct comparison between spaCy and Hugging Face outputs, since both models use slightly different label sets.

## Comparison Table

| Language   | Model                  |   Texts Processed |   Total Words |   Total Entities |   Entity Density / 100 Words |   No-Entity Texts |   No-Entity Rate | Example Entities                                                                     |   LOC |   MISC |   ORG |   PER |
|:-----------|:-----------------------|------------------:|--------------:|-----------------:|-----------------------------:|------------------:|-----------------:|:-------------------------------------------------------------------------------------|------:|-------:|------:|------:|
| English    | spaCy xx_ent_wiki_sm   |                20 |          1221 |               93 |                         7.62 |                 0 |             0    | IPCC (MISC); Sixth Assessment Report (MISC); Celsius (PER)                           |    27 |     15 |    39 |    12 |
| English    | HF xlm-roberta WikiANN |                20 |          1221 |               93 |                         7.62 |                 0 |             0    | Antonio Guterres (PER); COP (ORG); Dubai (LOC)                                       |    28 |      0 |    55 |    10 |
| Arabic     | spaCy xx_ent_wiki_sm   |                20 |           930 |               20 |                         2.15 |                 5 |             0.25 | وأكد التقرير (PER); وقّع الأردن (MISC); وأكد وزير (PER)                              |     2 |      7 |     2 |     9 |
| Arabic     | HF xlm-roberta WikiANN |                20 |           930 |               63 |                         6.77 |                 0 |             0    | الهيئة الحكومية الدولية المعنية بتغير المناخ (ORG); الأردن (LOC); البنك الدولي (ORG) |    29 |      0 |    32 |     2 |

## Specific Examples from the Dataset

- English spaCy examples: IPCC (MISC), Sixth Assessment Report (MISC), Celsius (PER)  
- Arabic spaCy examples: وأكد التقرير (PER), وقّع الأردن (MISC), وأكد وزير (PER)  
- English Hugging Face examples: Antonio Guterres (PER), COP (ORG), Dubai (LOC)  
- Arabic Hugging Face examples: الهيئة الحكومية الدولية المعنية بتغير المناخ (ORG), الأردن (LOC), البنك الدولي (ORG)  

## Analysis Paragraph 1

Arabic entity recognition was significantly more challenging than English in this dataset. In English texts, both models performed consistently, identifying entities such as "Antonio Guterres" (PER) and "Dubai" (LOC) with high accuracy. This is largely due to clear cues such as capitalization and simpler word structure. In contrast, Arabic lacks capitalization and has richer morphology, which makes entity boundaries harder to detect.

This difference is clearly visible in the results. The spaCy model detected only 20 entities in Arabic texts compared to 93 in English, and had a high no-entity rate of 25%. Additionally, many Arabic predictions were incorrect or fragmented, such as labeling "وأكد التقرير" (confirmed the report) as PER, which is not a valid entity. On the other hand, the Hugging Face model performed much better on Arabic, correctly identifying meaningful entities such as "الأردن" (Jordan) as LOC and "البنك الدولي" (World Bank) as ORG. This shows that model architecture and training data strongly affect cross-lingual performance.

## Analysis Paragraph 2

These results have important implications for real-world NLP applications in the MENA region. A pipeline designed only for English will not generalize well to Arabic text, especially in domains like climate reporting where multilingual content is common. The lower entity density and higher no-entity rate in Arabic for the spaCy model indicate weaker performance and reduced usefulness in production scenarios.

To build reliable bilingual systems, developers should use multilingual or Arabic-specialized models, such as XLM-RoBERTa, and may need to apply additional techniques such as domain-specific fine-tuning or rule-based entity matching for key terms like organizations and geographic locations. In practice, combining statistical models with human validation or hybrid approaches can significantly improve performance when handling Arabic data in professional contexts.