from pathlib import Path
import pandas as pd


class Discussion:
    def __init__(self, data_dir):
        folder = Path(data_dir).expanduser()
        self.name = folder.resolve().name

        self.proposals = pd.read_csv(
            folder / "proposals_en.csv", dtype=str, keep_default_na=False
        ).set_index("proposal_id", verify_integrity=True)

        required_columns = {"content_en", "content_original", "language"}

        if not required_columns.issubset(self.proposals.columns):
            raise ValueError("Missing required proposal columns.")

        votes = pd.read_csv(
            folder / "participants_proposals_matrix.csv",
            dtype=str,
            keep_default_na=False
        ).set_index("user_id", verify_integrity=True)

        if set(votes.columns) != set(self.proposals.index):
            raise ValueError("Proposal IDs do not match the voting matrix.")

        if not votes.isin(["1", "+1", "-1"]).all().all():
            raise ValueError("Votes must be 1 or -1.")

        self.votes = votes.loc[:, self.proposals.index].astype("int8")

    def describe(self):
        approved = self.votes.eq(1)
        approval_rates = approved.mean(axis=0) * 100
        languages = self.proposals["language"].str.strip()

        stats = {
            "Participants": len(self.votes),
            "Proposals": len(self.proposals),
            "Languages": languages[languages != ""].nunique(),
            "Mean approval (%)": round(approval_rates.mean(), 2),
            "Median approval (%)": round(approval_rates.median(), 2),
            "Minimum approval (%)": round(approval_rates.min(), 2),
            "Maximum approval (%)": round(approval_rates.max(), 2),
            "Participants approving no proposals": int((~approved.any(axis=1)).sum()),
            "Proposals with no approvals": int((~approved.any(axis=0)).sum()),
        }
        return pd.DataFrame({self.name: pd.Series(stats, dtype=object)})

    def print_description(self):
        print(self.describe().to_string())