#!/usr/bin/mawk -f 
# bench.fdr.dense2.awk of the LoL-align authors (precision and recall over all pairs pooled) with the metafold level:
# a wrong hit is a domain of another METAFOLD (Ghouzam et al. 2015); a hit of the same metafold and another fold is
# skipped at the family, superfamily and fold levels and is a true positive of the new metafold level (weight
# 1 / (domains of the metafold - domains of the fold)); the wrong hits that weigh against it are those of the queries that have such a
# relative (2026-10-28: before, those of every query did, which lowered its precision for no reason). The weight of a wrong hit is the original's.
# Run:  mawk -v META=fold_to_metafold.tsv -f bench_meta.fdr.dense2.awk scop_lookup.tsv hits.tsv
# Optional -v W=weights.tsv (query, family, superfamily, fold, metafold weight; weights.py): the group-weighted evaluation, in
# which every group of a level weighs the same (a query counts with the weight of its group at that level instead of 1: its
# true positives, its wrong hits and its share of the number of queries recall divides by). Without W every weight is 1 and
# the output is the unweighted one, bit for bit (and so with all weights 1). A wrong hit has one running total per level (it weighs by the query's weight
# at that level).
BEGIN{OFS="\t";
      while ((getline l < META) > 0) { split(l, a, "\t"); metaOfFold[a[1]] = a[2] }
      if (W != "") while ((getline l < W) > 0) { split(l, a, "\t"); wF[a[1]] = a[2] + 0; wS[a[1]] = a[3] + 0; wO[a[1]] = a[4] + 0; wM[a[1]] = a[5] + 0 }
      tp_meta = 0; fp_fam = 0; fp_sfam = 0; fp_fold = 0; fp_meta = 0;
      removeSelfHit = 1;
      tp_fam = 0; tp_sfam = 0; tp_fold = 0; fp = 0;	
      print "PREC_FAM","PREC_SFAM","PREC_FOLD","RECALL_FAM","RECALL_SFAM","RECALL_FOLD","what","PREC_META","RECALL_META";
}
FNR==NR{
	id2fam[$1]=$2; 
        famCnt[$2]++; 
        gsub(/\.[0-9]+$/,"",$2); 
        id2sfam[$1]=$2; 
        sfamCnt[$2]++; 
        gsub(/\.[0-9]+$/,"",$2); 
        id2fold[$1]=$2; 
        foldCnt[$2]++; 
        m = ($2 in metaOfFold) ? metaOfFold[$2] : $2; id2meta[$1] = m; metaCnt[m]++;
        next }
removeSelfHit == 1 { removeSelfHit = 0;
                queries = 0;
	        for(fam in famCnt){
		    famCnt[fam] = famCnt[fam] - 1;
		}
	        for(sfam in sfamCnt){
		    sfamCnt[sfam] = sfamCnt[sfam] -1;
		}
		for(fold in foldCnt){
		    foldCnt[fold] = foldCnt[fold] -1;
		}
		for(m in metaCnt){
		    metaCnt[m] = metaCnt[m] -1;
		}
		for(id in id2fam){
		  count =  (famCnt[id2fam[id]] != 0 && sfamCnt[id2sfam[id]] - famCnt[id2fam[id]] != 0 && foldCnt[id2fold[id]] - sfamCnt[id2sfam[id]] != 0);
		  queries = queries + count;
		  qm = count && (metaCnt[id2meta[id]] - foldCnt[id2fold[id]] != 0); queries_meta = queries_meta + qm; hasMeta[id] = qm;
		  if (W == "") { qF = queries; qS = queries; qO = queries; qM = queries_meta }
		  else if (count) { qF = qF + wF[id]; qS = qS + wS[id]; qO = qO + wO[id]; if (qm) qM = qM + wM[id] }
	        } 
}	
!($1 in id2fam) {next}	
!($2 in id2fam) {next}
$1 == $2 {next} # skip self hit

NR %2000 == 0 && (tp_fam+fp_fam)>0 && (tp_sfam+fp_sfam)>0 && (tp_fold+fp_fold)>0{ print tp_fam/(tp_fam+fp_fam), tp_sfam/(tp_sfam+fp_sfam), tp_fold/(tp_fold+fp_fold), tp_fam / qF, tp_sfam / qS, tp_fold / qO, tp_fam, (tp_meta+fp_meta>0) ? tp_meta/(tp_meta+fp_meta) : "NA", tp_meta / qM; }										       
(famCnt[id2fam[$1]] == 0 || sfamCnt[id2sfam[$1]] - famCnt[id2fam[$1]] == 0 || foldCnt[id2fold[$1]] - sfamCnt[id2sfam[$1]] == 0){ next } 
id2meta[$1] != id2meta[$2] {norm=(foldCnt[id2fold[$1]] - sfamCnt[id2sfam[$1]]); norm = (norm > famCnt[id2fam[$1]]) ? norm : famCnt[id2fam[$1]]; norm = (norm == 0) ? 1 : norm;
                      # the metafold level counts the wrong hits of the queries that have a metafold relative only (as its recall counts
                      # their relatives only); the other levels count those of every query, all of which have a relative there
                      if (W == "") { fp_fam = fp_fam + 1 / norm; fp_sfam = fp_sfam + 1 / norm; fp_fold = fp_fold + 1 / norm; if (hasMeta[$1]) fp_meta = fp_meta + 1 / norm }
                      else { fp_fam = fp_fam + wF[$1] / norm; fp_sfam = fp_sfam + wS[$1] / norm; fp_fold = fp_fold + wO[$1] / norm; if (hasMeta[$1]) fp_meta = fp_meta + wM[$1] / norm }
                      next }


id2fam[$1] == id2fam[$2] { norm=famCnt[id2fam[$1]];
	                   tp_fam = tp_fam + ((W == "" ? 1 : wF[$1]) / norm);
			   next }
id2fam[$1] != id2fam[$2] && id2sfam[$1] == id2sfam[$2]  { norm=(sfamCnt[id2sfam[$1]] - famCnt[id2fam[$1]]);
	                                                  tp_sfam = tp_sfam + ((W == "" ? 1 : wS[$1]) / norm);
							  next }
id2fold[$1] != id2fold[$2] { if (metaCnt[id2meta[$1]] - foldCnt[id2fold[$1]] > 0) tp_meta = tp_meta + (W == "" ? 1 : wM[$1]) / (metaCnt[id2meta[$1]] - foldCnt[id2fold[$1]]); next }
id2fam[$1] != id2fam[$2] && id2sfam[$1] != id2sfam[$2] && id2fold[$1] == id2fold[$2] { norm=(foldCnt[id2fold[$1]] - sfamCnt[id2sfam[$1]]); 
	                                                                               tp_fold = tp_fold + ((W == "" ? 1 : wO[$1]) / norm); 
										       next }

END{
       print tp_fam/(tp_fam+fp_fam), tp_sfam/(tp_sfam+fp_sfam), tp_fold/(tp_fold+fp_fold), tp_fam / qF, tp_sfam / qS, tp_fold / qO, tp_fam, (tp_meta+fp_meta>0) ? tp_meta/(tp_meta+fp_meta) : "NA", tp_meta / qM; 									       
       #print tp_fam, tp_sfam, tp_fold, fp;	
}
