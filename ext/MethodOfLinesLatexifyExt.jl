module MethodOfLinesLatexifyExt

using MethodOfLines: MethodOfLines
using Latexify: latexify

MethodOfLines.show_equations(eqs) = display(latexify(eqs))

end
