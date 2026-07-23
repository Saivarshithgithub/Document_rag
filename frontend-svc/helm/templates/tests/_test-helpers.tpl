{{/*
frontend-svc.testJobMeta — common metadata block (labels + hook annotations).
  Call with: {{- include "frontend-svc.testJobMeta" (dict "ctx" . "weight" "5") | nindent 2 }}
*/}}

{{- define "frontend-svc.testJobMeta" -}}
{{- $ctx := .ctx -}}
labels:
  {{- include "frontend-svc.labels" $ctx | nindent 2 }}
  app.kubernetes.io/component: test
annotations:
  helm.sh/hook: test
  helm.sh/hook-weight: {{ .weight | quote }}
  helm.sh/hook-delete-policy: hook-succeeded,before-hook-creation
{{- end }}
