// apps/hydroxl-cli/src/home.h
// Where HydroXL keeps its files, the settings of a first start, and models that other programs have already downloaded.
#pragma once

#include "config.h"

#include <iosfwd>
#include <string>
#include <vector>

namespace hydroxl_cli {

/// The folder of this user for settings, models and results when HydroXL was installed from a package:
/// ~/.local/share/hydroxl/data, on Windows %LOCALAPPDATA%\HydroXL. "" if the system does not name one.
std::string userDataFolder();

/// HYDROXL_ROOT if it is set. A package then looks for .hydroxl/config.toml in the current folder and up to five above
/// it, and takes userDataFolder() otherwise; a source checkout is found as detectRepoRoot() always did.
std::string findRoot(bool packaged);

/// Settings that differ in a package, which has no repository around it. To be set before load().
void setPackageDefaults(HydroXLConfig& cfg);

/// Writes the settings file and the models folder of a new installation. The backend is Metal if it works here, else the
/// CPU. Does nothing if there is a file. False, with a reason, if the folder cannot be written.
bool createSettings(HydroXLConfig& cfg, std::string& error);

/// A folder in which another program keeps models.
struct ModelPlace {
    std::string name;  ///< "LM Studio"
    std::string path;
};

/// The folders of LM Studio and the Hugging Face cache that exist here. Nothing in them is opened.
std::vector<ModelPlace> knownModelPlaces();

/// "" if the system names none.
std::string downloadsFolder();

/// How deep to look for models below a configured folder. Downloads is full of other things, so only two levels; no
/// limit (-1) anywhere else.
int levelsFor(const std::string& folder);

/// A folder as the user wrote it, complete and with ~ for the home folder.
std::string absolutePath(const std::string& given);

/// Looks for models in `places`, in Downloads if the answer is yes, and shows them. Folders are only added to the
/// settings after a yes. Reads only names; no model is moved, changed or deleted. An end of input means no.
/// Returns how many folders were added.
int searchForModels(HydroXLConfig& cfg, const std::vector<ModelPlace>& places, const std::string& downloads,
                    std::istream& in, std::ostream& out);

/// How to get a small first model, and how to use one that is somewhere else.
std::string howToGetAModel(const HydroXLConfig& cfg);

} // namespace hydroxl_cli
