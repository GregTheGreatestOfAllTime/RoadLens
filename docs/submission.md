# RoadLens | IIT Madras Road Safety Hackathon 2027

RoadLens helps a maintenance engineer decide which 100 metres of road to inspect first and see the images behind that choice.

## Idea Submission

1. **Theme.** Safer Speeds on Rural Roads and Highways. RoadLens supports maintenance and temporary warning decisions on fast approaches. It does not measure speed or set speed limits.
2. **Problem Definition.** A rider who spots a pothole late at highway speed has little time to brake or steer around it. A maintenance crew reviewing dashcam footage may see that same pothole in many frames and still need to work out where to send an inspector.
3. **Road Users and Place.** The first pilot would focus on two-wheeler riders and nearby drivers on a rural Indian highway approaching a village, especially at dusk or after rain when damage may be hard to see.
4. **Proposed Solution.** YOLO11s marks suspected damage in dashcam frames. ByteTrack groups repeated sightings. RoadLens matches timestamps to GPS, assigns each track to one roughly 100 m stretch and ranks comparable stretches by distinct track count. An engineer uses a Folium map in Streamlit to check the images before requesting a site visit.
5. **Novelty.** An image score can rise every time a camera sees the same pothole. RoadLens gives the inspector a way to trace a segment count back to individual tracks and challenge a duplicate or a misplaced detection. The contribution is this review workflow, not a new detector.
6. **Road Safety Impact.** Earlier inspection could lead to warnings or repairs before more riders face sudden evasive manoeuvres. Compare the first ten segments selected by RoadLens and by manual review on the same route. Have an independent inspector survey the whole route, then measure confirmed urgent sites found in each ten, urgent sites missed and median days to warning or repair. A longer study would compare injury crashes per vehicle-kilometre against similar untreated roads.
7. **Evidence.** [MoRTH's official 2022 release](https://www.pib.gov.in/PressReleasePage.aspx?PRID=1973295) reports 4,61,312 crashes and 1,68,491 deaths across India. The [organisers' theme brief](https://coers.iitm.ac.in/road-safety-hackathon-2027/) reports that rural areas accounted for 70.8% of road deaths in 2024. Neither figure estimates the share caused by surface damage or the lives RoadLens could save.
8. **Feasibility.** A district public works team could survey 10 km on a routine patrol using an existing vehicle, mounted camera, GPS phone and laptop. Allow roughly ₹2,000 for an initial review, assuming four staff-hours at ₹400 plus ₹400 for storage and incidentals. This planning estimate excludes new equipment, extra travel, licensing, independent field checks and repairs. Record actual staff time and cost per kilometre before expanding.

## Comparison With Prior Work

| Work | What It Measures | Difference for an Inspector |
| --- | --- | --- |
| [Kačan et al., iRAP-BH study](https://arxiv.org/abs/2211.04165) | A supervised model predicts over 40 safety attributes and refines them across video sequences. The dataset covers 2,300 km of georeferenced roads in Bosnia and Herzegovina. | Both approaches use consecutive frames. RoadLens links sightings of individual defects to reduce repeat counts rather than refining a broad set of road attributes. |
| [Jongwiriyanurak et al., V-RoAst](https://arxiv.org/abs/2408.10872) | Vision-language models answer zero-shot questions about iRAP attributes on over 2,000 Thai street images. The authors report difficulty with spatial judgements. | RoadLens uses a fixed set of damage classes and shows the bounding boxes behind each inspection candidate. It cannot answer arbitrary infrastructure questions. |

These studies address different tasks on different data. RoadLens has no head-to-head accuracy result, iRAP Star Rating or calibrated crash probability.

## What the Evidence Supports

The [recorded YOLO11s baseline](../results/validation_summary.json) covers 373 RDD2022 India validation images at input size 640. Precision was 0.502, recall 0.403 and mAP50 0.425. [Transverse cracks](../results/validation_class_metrics.csv) were particularly difficult, with D10 AP50 of 0.014. The 371 scored test images do not establish test accuracy. The [split checks](../README.md) cannot rule out related frames across partitions.

The synthetic route illustrates how the dashboard handles inspection decisions. It cannot validate tracking, GPS accuracy or ranking on a real drive. GPS locates the camera, not the defect. A split track can inflate a count and a single deep pothole may deserve attention ahead of many small cracks. Review weak coverage and GPS gaps separately. A blank segment does not establish safety. Rural, night and rain performance remains unverified.

## Pitch Deck Content

| Slide | Message | Visual or Talking Point |
| --- | --- | --- |
| 1. One Pothole, Many Frames | Count a suspected defect once and let the inspector check why it counted. | Show successive sightings beside one track and one segment entry. |
| 2. Where Should the Crew Stop? | On a fast village approach, a late swerve can put a rider in the path of another vehicle. | Follow the camera position to a 100 m section on the map. |
| 3. How the Engineer Decides | YOLO11s finds candidates, ByteTrack links them and GPS places them along the route. | Open the top row and inspect the supporting frame before dispatch. |
| 4. Prototype Evidence | The detector achieved 0.403 recall on 373 validation images. The route demo uses synthetic data. | Show a weak class alongside the map. Explain why a missed crack matters. |
| 5. Safety Outcome | The near-term goal is faster action on urgent sites without missing more of them. | Compare two top-ten lists with an independent survey and track time to action. |
| 6. First Deployment | Ask a district engineer to nominate a 10 km patrol route and a field reviewer. | Show the ₹2,000 review estimate and the additional costs to measure. |
| 7. Expansion and Roadmap | Check GPS drift and duplicate tracks first. Repeat on new routes in rain and darkness before adding districts. | Compare missed urgent sites and cost per kilometre by route and condition. |
| 8. Team and Support | Identify who built the detector, route processing and dashboard, and who evaluated them. | Add verified contributor names and skills before presenting. Request permission for a synchronised drive and access to maintenance records. |

## Two-Minute Demo Script

Record the running application, with the synthetic data label visible throughout. Use a sample with repeated sightings and an evidence frame. Confirm the actions against a fresh run before recording. Do not present sample annotations as live inference.

| Time | Screen Action | Narration |
| --- | --- | --- |
| 0:00 to 0:20 | Start on the route and show a sample frame. | Imagine approaching a village on a motorcycle. You spot a pothole just as a lorry draws alongside. The maintenance crew has footage of this road. Where should they stop first? We'll use a synthetic route to show that decision. |
| 0:20 to 0:40 | Follow the route on the Folium map and point to two neighbouring segments. | Here in Streamlit, we can follow the drive in roughly hundred-metre stretches. We match each frame's time to the GPS track. The marker tells us where the camera was, so the crew still needs to check the exact spot. |
| 0:40 to 1:00 | Select segment 1 and point to the sighting count above the track ID. | Here we kept the strongest of two scripted sightings. In the video pipeline, YOLO11s detects damage and ByteTrack links sightings across frames. We count that track once. If the tracker loses it and starts another track, the count can be too high. |
| 1:00 to 1:30 | Compare the top two rows. Locate the first on the map and open its supporting image. | This stretch comes first because it has more distinct tracks. Let's check what went into that number. Here's the image an engineer can use to question a detection before sending a crew. A single deep pothole farther down the list could still be more urgent. The ranking guides inspection. It doesn't predict crashes. |
| 1:30 to 2:00 | Return to the ranked route. Keep the evidence and synthetic label in view. | On 373 validation images, detector recall was about forty percent. An empty stretch on this map could still contain damage. Our next step is a ten-kilometre patrol with an independent inspector. We'll compare our first ten choices with manual review, check which urgent sites both methods missed and measure how long it takes to put up a warning or finish a repair. |

## Rules, Credits and Open Checks

Checked on 18 December 2026. The [IIT Madras CoERS page](https://coers.iitm.ac.in/road-safety-hackathon-2027/) lists 20 December 2026 as the deadline, teams of one to four and one team per person. It requires original work, credits, honest results and a reproducible repository. The demo section calls video optional, but the FAQ lists it as required alongside the repository and deck. Prepare all three. The script follows the specified 20/70/30-second split and the deck fits the recommended ten-slide limit. Portal-specific requirements remain unverified.

- **Sources.** The [MoRTH report PDF](https://morth.nic.in/sites/default/files/RA_2022_30_Oct.pdf) did not return readable report text. The national totals above come from the ministry's PIB release. The research comparisons use the linked abstracts.
- **Data.** Credit Arya et al., [RDD2022 v1](https://doi.org/10.6084/m9.figshare.21431547.v1). The [Figshare v1 metadata](https://api.figshare.com/v2/articles/21431547/versions/1) returned empty licence fields. The [authors' repository](https://github.com/sekilab/RoadDamageDetector) mentions CC BY-SA 4.0 for images alongside older releases. Confirm terms for the exact India images and annotations before sharing originals or annotated examples. Use cleared synthetic assets for the recording.
- **Software.** [Ultralytics](https://www.ultralytics.com/license) describes AGPL-3.0 and Enterprise options for YOLO code and weights. The [original ByteTrack licence](https://raw.githubusercontent.com/ifzhang/ByteTrack/main/LICENSE) is MIT and requires preserving its notice for covered copies. It does not determine the terms of the Ultralytics implementation. The [project licence](../LICENSE) is a placeholder. Resolve code and checkpoint rights, dependency notices including Streamlit and Folium, and map attribution before distribution.
- **Readiness.** Follow the [dashboard instructions](../README.md) on the recording machine. Check team credits, recording length and organiser access to the repository, video and deck. This draft is neither a recording nor a submission confirmation.
