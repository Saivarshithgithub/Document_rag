{{/*
Expand the name of the chart.
*/}}
{{- define "qdrant-svc.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "qdrant-svc.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}


{{/*
Common labels
*/}}
{{- define "qdrant-svc.labels" -}}
helm.sh/chart: {{ include "qdrant-svc.name" . }}-{{ .Chart.Version }}
app.kubernetes.io/name: {{ include "qdrant-svc.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "qdrant-svc.selectorLabels" -}}
app.kubernetes.io/name: {{ include "qdrant-svc.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
