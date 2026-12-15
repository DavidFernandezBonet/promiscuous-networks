# SC2 alternatives for Fig 4 (25 Nov)
David asked for another solution after the top-5 SC2 (4-C) lowered Spearman with CPD from 0.98 to 0.91 and had a floor at 0.4.
`eigs.csv.gz`: top 100 eigenvalues of B, pos/neg sums, CPD for the 3,910 Fig 4 graphs (scripts/fig4_sc_alternatives.py; rebuild check 5.6e-16).
Result: (l1+l2)/(l1+...+lk) ranks as well as the all-eigenvalue SC2 for k >= 20 (Spearman 0.979 at k = 20, 0.982 at k = 30, 0.979 at k = 100); it drops below k = 15 (0.96 at k = 10, 0.91 at k = 5). Floor = 2/k.
Not yet checked on the pooled e5 set (other N and geometries). No figure built.
