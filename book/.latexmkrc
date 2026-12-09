# Run `latexmk` inside book/ to compile main.tex with XeLaTeX into build/.
$pdf_mode = 5;
$out_dir = 'build';
@default_files = ('main.tex');
$xelatex = 'xelatex -interaction=nonstopmode -halt-on-error -file-line-error %O %S';
# \include writes one .aux per chapter, so build/ mirrors chapters/.
use File::Path qw(make_path);
make_path("$out_dir/chapters");
