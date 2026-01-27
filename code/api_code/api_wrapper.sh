#!/bin/bash

# Function to display usage
usage() {
    echo "Usage: $0 [-h|--help] [-a|--api] [-c|--ck CHEMSPACE KEY] [-e|--ek ENAMINE KEY] [-m|--mk MCULE KEY] [-f|--file INPUT FILENAME] [-o|--outfile RAW OUTPUT FILENAME] [-p|--parsed PARSED OUTPUT FILENAME]"
    echo
    echo "Optional arguments:"
    echo "  -h, --help       Show this help message and exit"
	echo "  -a, --api        Specify which API to use [must be 'chemspace', 'mcule', or 'enamine' (required)"
    echo "  -c, --ck         Specify the API Key for Chemspace (required)"
    echo "  -e, --ek         Specify the API Key for Enamine (optional)"
    echo "  -m, --mk         Specify the API Key for Mcule (optional)"
	echo "  -f, --file       Specify the input file of SMILE strings (required)"
	echo "  -o, --outfile    Specify the file name for the raw output (optional)"
	echo "  -p, --parsed     Specify the file name for the parsed output (optional)"
	echo "  -i, --ch         Specify the chunk number for a split dataset (optional)"
}

# Default values
TODAY=$(date +%m%d%Y)
DIRECTORY=""

api=""
chemspace_key=""
enamine_key=""
mcule_key=""
filename=""
outfile=""
parsed_outfile=""
failed_outfile=""
chunk=""

# Parse command-line options using getopt
OPTIONS=$(getopt -o ha:c:e:m:f:o:p:i: --long help,api:,ck:,ek:,mk:,file:,outfile:,parsed:,ch: -- "$@")
if [ $? -ne 0 ]; then
    usage
    exit 1
fi

# Note the quotes around "$OPTIONS": they are essential!
eval set -- "$OPTIONS"

# Process the options
while true; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
		-a | --api)
            api="$2"
            shift 2
            ;;
        -c | --ck)
            chemspace_key="$2"
            shift 2
            ;;
        -e | --ek)
            enamine_key="$2"
            shift 2
            ;;
        -m | --mk)
            mcule_key="$2"
            shift 2
            ;;
		-f | --file)
            filename="$2"
            shift 2
            ;;
        -o | --outfile)
            outfile="$2"
            shift 2
            ;;
        -p | --parsed)
            parsed_outfile="$2"
            shift 2
            ;;
		-i | --ch)
            chunk="$2"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Check if required arguments are provided
api_lower=$(echo "$api" | tr '[:upper:]' '[:lower:]')

if [ "$api_lower" = "chemspace" ]; then
	if [ -z "$chemspace_key" ]; then
		echo "Error: A chemspace key [-c|--ck] is required"
		usage
		exit 1
	fi
	
elif [ "$api_lower" = "mcule" ]; then
    if [ -z "$mcule_key" ]; then
		echo "Error: An mcule key [-m|--mk] is required"
		usage
		exit 1
	fi
	
elif [ "$api_lower" = "enamine" ]; then
    if [ -z "$enamine_key" ]; then
		echo "Error: An enamine key [-e|--ek] is required" ## Need to fix it so it is the password and username before implementing enamine
		usage
		exit 1
	fi
else
    echo "The specified API does not match the corresponding options. Try again using either 'chemspace', 'mcule', or 'enamine'."
fi

if [ -z "$filename" ]; then
    echo "Error: An input file name [-f|--file] is required"
    usage
    exit 1
fi


if [ ! -f "$filename" ]; then
    echo "File not found: $FILENAME"
    exit 1
fi

## Initializing the 
if [ -z "$chunk" ]; then
    DIRECTORY="api_responses/${TODAY}_${chunk}"
else
	DIRECTORY="api_responses/${TODAY}"
fi

if [ ! -d "$DIRECTORY" ]; then
  # If the directory does not exist, create it
  mkdir -p "$DIRECTORY"
else
  # If the directory exists, print a message
  echo "Directory $DIRECTORY already exists."
fi

outfile="${DIRECTORY}/${TODAY}_responses.json"
parsed_outfile="${DIRECTORY}/${TODAY}_responses_parsed.csv"
failed_outfile="${DIRECTORY}/${TODAY}_responses_failed.csv"
missed_smiles_outfile="${DIRECTORY}/${TODAY}_smiles_not_found.csv"

# Running the different API's 


if [ "$api_lower" = "chemspace" ]; then

    bash chemspace.sh -k "$chemspace_key" -f "$filename" -o "$outfile"
	python parse_api.py --filename "$outfile" --outfile "$parsed_outfile" --failed_outfile "$failed_outfile" --original_file "$filename"
	
	
elif [ "$api_lower" = "mcule" ]; then
    
	python run_apis.py --filename "$filename" --api "$api_lower" --mcule_token "$mcule_key" --outfile "$parsed_outfile" --failed_outfile "$failed_outfile" --missed_outfile "$missed_smiles_outfile"
	#python parse_api.py --filename "$outfile" --outfile "$parsed_outfile" --failed_outfile "$failed_outfile" --original_file "$filename"
	
elif [ "$api_lower" = "enamine" ]; then
    echo "The variable is 'cherry'"
	echo 
	#python parse_api.py --filename "$outfile" --outfile "$parsed_outfile" --failed_outfile "$failed_outfile" --original_file "$filename"
	
else
    echo "The specified API does not match the corresponding options. Try again using either 'chemspace', 'mcule', or 'enamine'."
fi

## Tar.gz all the output files and then removing the files to clear up storage
## Comment if you want just the raw output, the tarring is good for CHTC
tar -czvf ${chunk}.tar.gz ${DIRECTORY} 
#rm -rf ${DIRECTORY}

### Example Run
## ./api_wrapper.sh --api chemspace --ck {API_KEY} --file ../chunks/chunk_0/smiles.txt 
## ./api_wrapper.sh --api mcule --mk {API_KEY} --file ../chunks/chunk_0/smiles.txt 