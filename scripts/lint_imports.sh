#!/bin/bash

set -eu

# Initialize a variable to keep track of errors
errors=0

# The package depends on langchain-core only: no langchain, langchain_experimental
# or langchain_community imports.
git --no-pager grep '^from langchain\.' -- langchain_aperiodic && errors=$((errors+1))
git --no-pager grep '^from langchain_experimental\.' -- langchain_aperiodic && errors=$((errors+1))
git --no-pager grep '^from langchain_community\.' -- langchain_aperiodic && errors=$((errors+1))

# Decide on an exit status based on the errors
if [ "$errors" -gt 0 ]; then
    exit 1
else
    exit 0
fi
