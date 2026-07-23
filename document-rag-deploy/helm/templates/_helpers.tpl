{{/*
Expand the name of the chart.
*/}}
{{- define "document-rag-deploy.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}


{{/*
Create a default fully qualified app name.*/}}
{{- define "document-rag-deploy.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "document-rag-deploy.labels" -}}
helm.sh/chart: {{ include "document-rag-deploy.name" . }}-{{ .Chart.Version }}
app.kubernetes.io/name: {{ include "document-rag-deploy.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}
