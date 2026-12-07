# TalkVision — Live Stage Presence & Movement Tracker

TalkVision helps speakers, presenters, and students practice talks or pitches by tracking movement across stage zones, checking body posture in real time, building a movement heatmap, and generating a coaching report.

## Live Demo
https://talkvision.streamlit.app/

## Features
* **Live Stage Movement Heatmap**: Tracks movement across **Left**, **Center**, and **Right** stage zones and renders a live heatmap overlay or standalone heatmap view.
* **Mirror-Safe Posture Analysis**: Compares shoulder width against wrist and elbow span to classify **Open Posture**, **Balanced Posture**, and **Closed Posture** reliably on mirrored camera feeds.
* **Hand Gesture Tracking**: Tracks hand landmarks and counts hand gesture bursts during practice sessions.
* **Coaching Report & Exports**: Calculates an overall presence score, gives practical delivery suggestions, and exports the coaching report (`.txt`), heatmap image (`.png`), and session metrics (`.csv`).
* **Interactive Controls & User Guide**: Includes sidebar visualization controls, session reset, analytics charts, and a built-in user guide tab.

## Project Structure
```text
talkvision-stage-presence-tracker/
├── app.py
├── holistic_landmarker.task
├── requirements.txt
├── packages.txt
├── .gitignore
└── README.md
