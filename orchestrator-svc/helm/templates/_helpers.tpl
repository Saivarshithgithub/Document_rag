{{/*
Expand the name of the chart.
*/}}
{{- define "orchestrator-svc.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "orchestrator-svc.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "orchestrator-svc.labels" -}}
helm.sh/chart: {{ include "orchestrator-svc.name" . }}-{{ .Chart.Version }}
app.kubernetes.io/name: {{ include "orchestrator-svc.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "orchestrator-svc.selectorLabels" -}}
app.kubernetes.io/name: {{ include "orchestrator-svc.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
