#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$HOME/PUC_DOC/Score-Driven/trabalho_SDM}"
PKG="$DEST/SDM_relatorio_editavel"
ZIP="$DEST/SDM_relatorio_editavel.zip"

rm -rf "$PKG"
rm -f "$ZIP"

mkdir -p \
  "$PKG/docs/relatorio_pdf" \
  "$PKG/literatura" \
  "$PKG/resultados/auditoria" \
  "$PKG/resultados/eda" \
  "$PKG/resultados/gas/diagnosticos/treino1/GAS-t-sigma/com_dummies" \
  "$PKG/resultados/smc_ar1" \
  "$PKG/resultados/previsao/GAS-t-sigma" \
  "$PKG/resultados/comparacao"

cp "$REPO_ROOT/docs/relatorio_pdf/relatorio_completo.tex" "$PKG/docs/relatorio_pdf/"
cp "$REPO_ROOT/docs/relatorio_pdf/README.md" "$PKG/docs/relatorio_pdf/"
cp "$REPO_ROOT/docs/relatorio_pdf/gerar_tabelas.py" "$PKG/docs/relatorio_pdf/"
cp "$REPO_ROOT/literatura/referencias_SDM_ONS.bib" "$PKG/literatura/"

cp "$REPO_ROOT/resultados/auditoria/serie_sin_quebras.png" "$PKG/resultados/auditoria/"
cp "$REPO_ROOT/resultados/auditoria/participacao_subsistemas.png" "$PKG/resultados/auditoria/"
cp "$REPO_ROOT/resultados/eda/serie_diaria.png" "$REPO_ROOT/resultados/eda/fac_facp.png" "$REPO_ROOT/resultados/eda/fac_longa.png" "$REPO_ROOT/resultados/eda/periodograma.png" "$REPO_ROOT/resultados/eda/perfil_semanal.png" "$REPO_ROOT/resultados/eda/perfil_anual.png" "$PKG/resultados/eda/"
cp "$REPO_ROOT/resultados/gas/componentes_treino2.png" "$PKG/resultados/gas/"
cp "$REPO_ROOT/resultados/gas/diagnosticos/treino1/GAS-t-sigma/com_dummies/diagnosticos.png" "$PKG/resultados/gas/diagnosticos/treino1/GAS-t-sigma/com_dummies/"
cp "$REPO_ROOT/resultados/smc_ar1/smc_ar1.png" "$PKG/resultados/smc_ar1/"
cp "$REPO_ROOT/resultados/previsao/GAS-t-sigma/previsoes_oos.png" "$REPO_ROOT/resultados/previsao/GAS-t-sigma/pit_oos.png" "$PKG/resultados/previsao/GAS-t-sigma/"
cp "$REPO_ROOT/resultados/comparacao/crps_por_modelo.png" "$REPO_ROOT/resultados/comparacao/vies_mensal.png" "$REPO_ROOT/resultados/comparacao/tabela_CRPS.tex" "$REPO_ROOT/resultados/comparacao/tabela_MAE.tex" "$REPO_ROOT/resultados/comparacao/tabela_RMSE.tex" "$REPO_ROOT/resultados/comparacao/tabela_coverage90.tex" "$PKG/resultados/comparacao/"

if [[ -f "$REPO_ROOT/docs/relatorio_pdf/relatorio_completo.pdf" ]]; then
  cp "$REPO_ROOT/docs/relatorio_pdf/relatorio_completo.pdf" "$PKG/docs/relatorio_pdf/"
fi

cat > "$PKG/COMPILAR.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/docs/relatorio_pdf"
pdflatex -interaction=nonstopmode relatorio_completo.tex
pdflatex -interaction=nonstopmode relatorio_completo.tex
echo "PDF gerado:"
ls -lh relatorio_completo.pdf
EOF
chmod +x "$PKG/COMPILAR.sh"

cat > "$PKG/LEIA-ME.txt" <<'EOF'
PACOTE EDITAVEL - SDM 2026

Fonte principal:
  docs/relatorio_pdf/relatorio_completo.tex

Para compilar:
  ./COMPILAR.sh

A estrutura de pastas foi preservada para que os caminhos das figuras e tabelas funcionem sem alteracao.
EOF

python3 - "$PKG" "$ZIP" <<'PY'
import os, sys, zipfile
pkg, out = sys.argv[1], sys.argv[2]
base = os.path.dirname(pkg)
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(pkg):
        for fn in files:
            path = os.path.join(root, fn)
            arc = os.path.relpath(path, base)
            z.write(path, arc)
print(out)
PY

echo "Pacote criado:"
ls -lh "$ZIP"
echo "Descompactado em: $PKG"
