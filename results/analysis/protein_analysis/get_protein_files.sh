mkdir -p main_structs extra_structs

download_af_structure() {
    local uniprot_id=$1
    local outdir=$2

    # Construct AlphaFold DB v6 URL directly — the API call was removed because it
    # returns empty responses in restricted network environments. The v6 filename
    # convention is stable for all entries in the current release.
    local af_url="https://alphafold.ebi.ac.uk/files/AF-${uniprot_id}-F1-model_v6.cif"

    echo "Trying AlphaFold DB for $uniprot_id..."
    if wget -q --spider "$af_url" 2>/dev/null; then
        echo "Downloading $uniprot_id from AlphaFold DB"
        wget -nc -P "$outdir" "$af_url"
        return
    fi

    # AlphaFold DB v6 covers UniProt reference proteomes. Viral and some non-model
    # organism proteins may be absent. Fall back to ESMFold (Meta AI), which covers
    # ~700M+ metagenomic sequences and many viral proteins.
    local esm_url="https://api.esmatlas.com/fetchPredictedStructure/${uniprot_id}"
    echo "WARNING: $uniprot_id not found in AlphaFold DB — trying ESMFold..."
    local http_status
    http_status=$(curl -s -o /dev/null -w "%{http_code}" "$esm_url")
    if [ "$http_status" = "200" ]; then
        echo "Downloading $uniprot_id from ESMFold"
        curl -s "$esm_url" -o "${outdir}/ESM-${uniprot_id}.pdb"
        return
    fi

    echo "ERROR: No structure found for $uniprot_id in AlphaFold DB or ESMFold"
}

# Main assays (queries)
for id in P03308 P37840 Q8TD30 Q92551 O15296 P04637 P26599 P28482; do
    download_af_structure "$id" main_structs
done

# Extra assays (targets)
for id in P14618 P04062 P42345 P39748; do
    download_af_structure "$id" extra_structs
done
