# Dataset Strategy — Phase 1 Research Output

## 1. Primary candidate: FruitNet (Mendeley Data, Version 3)

**Source:** https://data.mendeley.com/datasets/b6fftwbr2v/3  
**DOI:** 10.17632/b6fftwbr2v.3  
**License shown by Mendeley:** CC BY 4.0  
**Authors:** Vishal Meshram and Kailas Patil  
**Fruit types described:** apple, banana, guava, lime, orange, pomegranate  
**Source quality folders:** Good, Bad, Mixed

The AgML Hugging Face conversion reports 19,526 images with the following counts:

| Source label | Images | Approx. share |
|---|---:|---:|
| Good | 11,664 | 59.7% |
| Bad | 6,788 | 34.8% |
| Mixed | 1,074 | 5.5% |
| Total | 19,526 | 100% |

The original paper's detailed per-fruit table indicates that Good pomegranate images are heavily overrepresented (5,940) compared with Good images for the other fruit types (approximately 1.1k each).

### Suitability assessment

- Good and Bad are candidate sources for single-fruit classification, subject to visual audit.
- The source `Mixed` class is **not approved** for direct use in the one-fruit-per-image task. A 2025 paper describes it as containing both fresh and rotten items in a single image and excludes it from a single-image freshness-classification experiment.
- The Mendeley V3 prose says 14,700+ images while the original paper's detailed table and AgML conversion report 19,526. Verify the actual archive and counts locally.
- The dataset is Indian-fruit imagery; it does not establish generalization to local Uzbekistan fruit supply chains or warehouse capture setups.

## 2. Secondary candidate: FruitQ / FruQ-DB family

Recent literature describes FruitQ as 9,421 images across 11 fruit types, with Fresh, Mild, and Rotten labels. This appears closer to a three-level single-image quality concept than FruitNet's `Mixed` label. However, the data are extracted from YouTube time-lapse videos, and frame-level leakage, near-duplicates, capture context, download source, and license/redistribution terms must be independently checked before adoption.

Potential terminology mapping for review only:

| FruitQ label | Possible project concept | Mapping status |
|---|---|---|
| Fresh | GOOD | Candidate only |
| Mild | MIXED / intermediate | Candidate only; domain review required |
| Rotten | BAD | Candidate only |

Do not merge FruitNet and FruitQ labels until a written common annotation rubric exists. Similar names do not guarantee identical visual definitions.

## 3. Not suitable as the main three-class source: Fresh and Rotten Fruits

The AgML/Hugging Face version contains 3,200 raw images across eight fruit types with only Fresh and Rotten labels (and a separate augmented configuration). It does not natively provide the requested Good/Mixed/Bad taxonomy. It can be considered for a binary baseline or a later supplementary experiment, but it cannot supply the project's Mixed class without new annotations.

## 4. Required dataset acquisition controls

For every downloaded dataset, record:

- canonical source URL and DOI/version;
- authors and license;
- retrieval date;
- archive filename and SHA-256;
- extracted file count and image count by label and fruit type;
- original vs augmented status;
- source group/video/fruit identity where available;
- duplicate and near-duplicate audit results;
- annotation interpretation and any relabeling history.

## 5. Phase 2 selection rule

The dataset is accepted for training only if:

1. The source and license are recorded.
2. The downloaded archive is reproducibly identified.
3. Every included image satisfies the single-target-fruit policy.
4. Every included label matches the approved annotation handbook.
5. Good/Mixed/Bad has enough valid samples per supported fruit type.
6. Train/validation/test splitting can prevent duplicates or adjacent video frames from crossing splits.
7. An external target-domain test set is planned.

If the available source cannot meet the three-class policy, reduce the supported scope or collect a correctly labelled single-fruit dataset. Never force mismatched source labels into the required taxonomy.
