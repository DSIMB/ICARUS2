#!/usr/bin/mawk -f
# bench.noselfhit.awk of the LoL-align authors (sensitivity up to the first wrong hit per query) with the metafold level
# (Ghouzam et al. 2015): a wrong hit is a domain of another METAFOLD, not of another fold. A hit of the same metafold and
# another fold is no longer wrong; at the family, superfamily and fold levels it is skipped (as a hit of the same fold and
# another superfamily is at the superfamily level), at the new metafold level it is the relative: same metafold, other fold.
# Run:  mawk -v META=fold_to_metafold.tsv -f bench_meta.noselfhit.awk scop_lookup.tsv hits.tsv
# Columns as the original, with META (the metafold-level value, NA for a query without a metafold relative) and METACNT
# (the metafold's domains) added at the END so that the original columns keep their places. The queries counted are the
# original ones (a family, a superfamily and a fold relative).
BEGIN{OFS="\t";
      while ((getline l < META) > 0) { split(l, a, "\t"); metaOfFold[a[1]] = a[2] }
      print "NAME","SCOP","FAM","SFAM","FOLD","FP","FAMCNT","SFAMCNT","FOLDCNT","META","METACNT";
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
!($1 in id2fam) {next}
!($2 in id2fam) {foundFp[$1]++; next}
$1 == $2 {next} # skip self hit
foundFp[$1] < 1 && id2meta[$1] != id2meta[$2] {foundFp[$1]++; next}
foundFp[$1] < 1 && id2fam[$1] == id2fam[$2] { foundFam[$1]++; next }
foundFp[$1] < 1 && id2fam[$1] != id2fam[$2] && id2sfam[$1] == id2sfam[$2] { foundSFam[$1]++; next }
foundFp[$1] < 1 && id2fam[$1] != id2fam[$2] && id2sfam[$1] != id2sfam[$2] && id2fold[$1] == id2fold[$2] { foundFold[$1]++; next }
foundFp[$1] < 1 && id2fold[$1] != id2fold[$2] { foundMeta[$1]++; next }
END{ 
   for(i in id2fam){
      if(id2fam[i] != "" && famCnt[id2fam[i]] > 1  && sfamCnt[id2sfam[i]] - famCnt[id2fam[i]] > 0 && foldCnt[id2fold[i]] - sfamCnt[id2sfam[i]] > 0){	   
        famVal=foundFam[i]/(famCnt[id2fam[i]] - 1);
        sfamVal=foundSFam[i]/(sfamCnt[id2sfam[i]] - (famCnt[id2fam[i]] ));
        foldVal=foundFold[i]/(foldCnt[id2fold[i]] - (sfamCnt[id2sfam[i]]));
        mden = metaCnt[id2meta[i]] - foldCnt[id2fold[i]];
        metaVal = (mden > 0) ? foundMeta[i]/mden : "NA";
	fpCnt = (foundFp[i] == "") ? 0 : foundFp[i]; 
        print i,id2fam[i],famVal,sfamVal,foldVal,fpCnt,famCnt[id2fam[i]],sfamCnt[id2sfam[i]],foldCnt[id2fold[i]],metaVal,metaCnt[id2meta[i]];
      }
   }  
}
