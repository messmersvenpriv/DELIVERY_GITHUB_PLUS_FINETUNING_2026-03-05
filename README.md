# HKA_EKG_Signalverarbeitung

Dieses Projekt entwickelt und evaluiert KI-Modelle zur EKG-Signalverarbeitung. Ziel ist eine robuste, reproduzierbare Analyse von kardialen Merkmalen auf 1D-EKG-Daten.

Der Hauptteil des Projekts ist aus: https://github.com/lukpausr/HKA_EKG_Signalverarbeitung entnommen. Die Funktion basiert auf dem dort vorhandenen Modell und den implementierungen. 

## Was die KI in diesem Projekt macht

- Erkennung und Segmentierung zentraler EKG-Strukturen (u. a. P-Wave, P-Peak, QRS, R-Peak, T-Wave, T-Peak)
- Vergleich von Modellständen über einheitliche Metriken (z. B. Jaccard, toleranzbasierte F1-Werte)
- Unterstützung der Übertragung zwischen Datendomänen (PTB-XL und PCB)

## Nutzen

- Schnellere und konsistentere Auswertung großer EKG-Datenmengen
- Objektive Vergleichbarkeit zwischen Trainings- und Modellversionen
- Technische Grundlage für weiterführende Modelloptimierung und Validierung

## Hintergrund

Die Arbeit baut auf einem PTB-XL-basierten Modell auf. Ein Finetuning auf PCB-Daten wurde durchgeführt, um die Domänenanpassung zu verbessern. Relevante Zusatzartefakte (Plots, Skripte, Checkpoint) sind als ergänzendes Material abgelegt.

## Projektstruktur (kurz)

- `config/` – Konfigurationen
- `data/` – Datenlogik und Datamodule
- `model/` – Modellarchitektur
- `training/` – Training/Finetuning
- `evaluation/` – Evaluation und Auswertung
- `preprocessing/`, `preprocessing_matlab/` – Vorverarbeitung
- `ft_addons/` – ergänzende Abgabe-Artefakte

## Hinweis zum Zusatzmaterial

Eine kurze Übersicht über die enthaltenen Zusatzartefakte liegt in:

- `ft_addons/README.md`
