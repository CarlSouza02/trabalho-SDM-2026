# Relatório final em LaTeX

Este diretório contém a fonte versionada do relatório técnico final.

## Compilação

A partir de \`docs/relatorio_pdf/\`:

\`\`\`bash
pdflatex relatorio_completo.tex
pdflatex relatorio_completo.tex
\`\`\`

As figuras e tabelas são lidas diretamente de \`../../resultados/\`, evitando cópias divergentes.

## Regenerar tabelas locais

\`\`\`bash
python gerar_tabelas.py
\`\`\`

O relatório principal atualmente referencia diretamente as tabelas consolidadas em
\`resultados/comparacao/\`; a pasta \`tabelas/\` serve como snapshot reproduzível opcional.
