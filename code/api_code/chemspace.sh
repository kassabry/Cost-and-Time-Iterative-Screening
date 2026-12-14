#!/bin/bash


## API categories:
### CSSS - In-stock Compounds Screening
### CSMS - Make-on-Demand Screening
### CSSB - In-stock Building Blocks
### CSCS - Custom Request
### CSMB - Make-on-Demand Building Blocks

## Running:
##Example
# ./chemspace.sh pria_data/combined_smiles.txt 
# ./chemspace.sh your_text_file.txt output_file.json parsed_outfile.csv -- the 3rd/4th argument is optional 


# Function to display usage
usage() {
    echo "Usage: $0 [-k|--key] [-f|--file] [--o|-outfile]"
    echo
    echo "Optional arguments:"
    echo "  -k, --key   	 Specify the API Key for Chemspace (required)"
	echo "  -f, --file       Specify the input file of SMILE strings (required)"
	echo "  -o, --outfile    Specify the file name for the raw output (optional)"
}

# Function to display the loading bar
show_progress() {
    local current=$1
    local total=$2
    local width=50  # Width of the loading bar

    # Calculate the percentage
    local percent=$(( 100 * current / total ))
    local filled=$(( width * current / total ))
    local empty=$(( width - filled ))

    # Create the bar
    local bar="["
    for ((i=0; i<filled; i++)); do
        bar="${bar}#"
    done
    for ((i=0; i<empty; i++)); do
        bar="${bar} "
    done
    bar="${bar}] ${percent}% (${current}/${total})"

    # Print the bar
    echo -ne "\r${bar}"
}

# Default values
TODAY=$(date +%m%d%Y)
DIRECTORY="api_responses/${TODAY}"

KEY=""
FILENAME=""
OUTFILE="${DIRECTORY}/${TODAY}_responses.json"


# Parse command-line options using getopt
OPTIONS=$(getopt -o k:f:o: --long key:,file:,outfile: -- "$@")
if [ $? -ne 0 ]; then
    usage
    exit 1
fi

# Note the quotes around "$OPTIONS": they are essential!
eval set -- "$OPTIONS"

# Process the options
while true; do
    case "$1" in
        -k | --key)
            KEY="$2"
            shift 2
            ;;
        -f | --file)
            FILENAME="$2"
            shift 2
            ;;
        -o | --outfile)
            OUTFILE="$2"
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

## If getting the unauthorized message -- run in git bash -- theres a problem with jq 

#token_response=$(curl -X GET "https://api.chem-space.com/auth/token" -H  "Accept: application/json" -H  "Authorization: Bearer $key")

API_ENDPOINT="https://api.chem-space.com/auth/token"
# Function to make API request and store response in a variable
make_api_request() {
    local url="$1"
    local result_var="$2"
    # Make the API request using curl and store response in the specified variable
    response=$(curl -s "$url" -H  "Accept: application/json" -H  "Authorization: Bearer $KEY")
    # Store the response in the result variable
    eval "$result_var='$response'"
}

# First API request
make_api_request "$API_ENDPOINT" response1

# Check if the first API request was successful (optional)
if [ -z "$response1" ]; then
    echo "Failed to fetch data from $API_ENDPOINT1"
    exit 1
fi

# Display or use response1 as needed
echo "Response from $API_ENDPOINT1:"
echo "$response1"

# Example of extracting data from response1 and using it in the second API request
# Assuming the first API response is JSON and you want to extract a value for the second request
# Here, jq (a command-line JSON processor) is used for illustrative purposes
# Adjust based on the actual structure of your API responses

# Extracting some value from response1 using jq (if response is JSON)
#TOKEN=$(echo "$response1" | grep -o '"access_token": "[^"]*' | cut -d '"' -f 4)
TOKEN=$(echo "$response1" | jq -r '.access_token')
echo "$TOKEN"

# Duration to check (in seconds)
DURATION=10800  # 3 hours
START_TIME=$(date +%s)

total_lines=$(wc -l < "$FILENAME")
current_line=0

# Read the file line by line
while read -r line; do
    # Need to update token after 4 hours of runtime, but updating every 3 hours for safety
	CURRENT_TIME=$(date +%s)
    ELAPSED_TIME=$((CURRENT_TIME - START_TIME))
	 if [ "$ELAPSED_TIME" -ge "$DURATION" ]; then
        echo "3 hours have passed. Resetting Token"
        make_api_request "$API_ENDPOINT" response1
		TOKEN=$(echo "$response1" | jq -r '.access_token')
		# Update start time to current time so as not to always refresh
		START_TIME=$(date +%s)
    fi
	
	# Make API request for each line
    #echo "Sending API request with line: $line"

	response=$(curl -s -X POST "https://api.chem-space.com/v4/search/exact?shipToCountry=US&categories=CSSS,CSMS" -H "Accept: application/json" -F "SMILES=$line" -H "Authorization: Bearer $TOKEN" -H "Content-Type: multipart/form-data" "$API_ENDPOINT")
    
	echo "$response" >> "$OUTFILE"
	# Increment the current line count
    current_line=$((current_line + 1))

    # Update the progress bar 
    #show_progress $current_line $total_lines ## --- uncommment this line if you want to see the progress bar and are running it locally
	# Add sleep if needed to avoid hitting rate limits --- 40 per minute 
	sleep 0.6
done < "$FILENAME"



####################################################################################################################################

