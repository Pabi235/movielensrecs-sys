"""Two-Tower neural retrieval models (ID-only MLP and Feature/History-enriched towers)."""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from recommender.models.matrix_factorization import MatrixFactorizationModel, SimpleTwoTower


class RetrievalModel(nn.Module):
    """
    Two-Tower MLP retrieval model that properly respects embedding_dim, hidden_dim,
    and output_dim from configuration (Fixes B6) and makes LayerNorm optional (Fixes B4).
    """
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        output_dim: int = 128,
        use_layer_norm: bool = False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.use_layer_norm = use_layer_norm

        user_layers: List[nn.Module] = [
            nn.Embedding(num_embeddings=num_users, embedding_dim=embedding_dim)
        ]
        movie_layers: List[nn.Module] = [
            nn.Embedding(num_embeddings=num_movies, embedding_dim=embedding_dim)
        ]

        if use_layer_norm:
            user_layers.append(nn.LayerNorm(embedding_dim))
            movie_layers.append(nn.LayerNorm(embedding_dim))

        user_layers.extend([
            nn.Linear(in_features=embedding_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=output_dim),
        ])
        movie_layers.extend([
            nn.Linear(in_features=embedding_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=output_dim),
        ])

        self.user_tower = nn.Sequential(*user_layers)
        self.movie_tower = nn.Sequential(*movie_layers)

    def get_user_embeddings(self, user_indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.user_tower(user_indices), dim=-1)

    def get_movie_embeddings(self, movie_indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.movie_tower(movie_indices), dim=-1)

    def forward(
        self, user_indices: torch.Tensor, movie_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.user_tower(user_indices), self.movie_tower(movie_indices)


class FeatureEnrichedRetrievalModel(nn.Module):
    """
    Feature & History Enriched Two-Tower Model (Fixes A4, C4, C5):
      - User Tower: Concatenates User ID embedding with mean-pooled historical movie
        embeddings. During training, masks out the target movie being predicted to
        prevent target leakage (Review Section C4 warning).
      - Movie Tower: Concatenates Movie ID embedding, projected multi-hot genre
        representation, and standardized release year feature.
    """
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        movie_genre_features: torch.Tensor,
        movie_year_features: torch.Tensor,
        user_history_padded: torch.Tensor,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        output_dim: int = 128,
    ):
        super().__init__()
        self.padding_idx = num_movies
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(
            num_movies + 1, embedding_dim, padding_idx=self.padding_idx
        )
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.movie_embedding.weight, std=0.01)
        with torch.no_grad():
            self.movie_embedding.weight[self.padding_idx].fill_(0.0)

        self.register_buffer("movie_genre_features", movie_genre_features.float())
        self.register_buffer(
            "movie_year_features", movie_year_features.float().unsqueeze(-1)
        )
        self.register_buffer("user_history_padded", user_history_padded.long())

        num_genres = movie_genre_features.shape[1]
        genre_dim = max(embedding_dim // 2, 8)
        self.genre_proj = nn.Linear(num_genres, genre_dim)

        self.user_mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.movie_mlp = nn.Sequential(
            nn.Linear(embedding_dim + genre_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode_user(
        self,
        user_indices: torch.Tensor,
        target_movie_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        u_emb = self.user_embedding(user_indices)
        hist_ids = self.user_history_padded[user_indices]  # [B, H]
        if target_movie_indices is not None:
            # Exclude the current target movie from history aggregation to prevent label leakage
            hist_ids = hist_ids.masked_fill(
                hist_ids == target_movie_indices.unsqueeze(1), self.padding_idx
            )

        # Fused mean-pooled lookup avoids materializing a [B, H, D] intermediate tensor
        hist_pooled = F.embedding_bag(
            hist_ids,
            self.movie_embedding.weight,
            mode="mean",
            padding_idx=self.padding_idx,
        )

        return self.user_mlp(torch.cat([u_emb, hist_pooled], dim=-1))

    def encode_movie(self, movie_indices: torch.Tensor) -> torch.Tensor:
        m_emb = self.movie_embedding(movie_indices)
        g_emb = F.relu(self.genre_proj(self.movie_genre_features[movie_indices]))
        y_feat = self.movie_year_features[movie_indices]
        return self.movie_mlp(torch.cat([m_emb, g_emb, y_feat], dim=-1))

    def get_user_embeddings(self, user_indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode_user(user_indices, target_movie_indices=None), dim=-1)

    def get_movie_embeddings(self, movie_indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode_movie(movie_indices), dim=-1)

    def forward(
        self, user_indices: torch.Tensor, movie_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.encode_user(user_indices, target_movie_indices=movie_indices),
            self.encode_movie(movie_indices),
        )


def build_model_from_config(
    config: Dict,
    num_users: int,
    num_movies: int,
    device: torch.device,
    movie_genre_features: Optional[torch.Tensor] = None,
    movie_year_features: Optional[torch.Tensor] = None,
    user_history_padded: Optional[torch.Tensor] = None,
) -> nn.Module:
    model_type = config.get("model_type", "mlp_two_tower")
    embedding_dim = config.get("embedding_dim", 64)
    hidden_dim = config.get("hidden_dim", 256)
    output_dim = config.get("output_dim", 128)

    if model_type == "matrix_factorization":
        model = MatrixFactorizationModel(
            num_users=num_users,
            num_movies=num_movies,
            embedding_dim=embedding_dim,
            normalize=config.get("normalize_embeddings", False),
        )
    elif model_type == "simple_two_tower":
        model = SimpleTwoTower(
            num_users=num_users,
            num_movies=num_movies,
            embedding_dim=embedding_dim,
            normalize=True,
        )
    elif model_type == "feature_two_tower":
        if (
            movie_genre_features is None
            or movie_year_features is None
            or user_history_padded is None
        ):
            raise ValueError("feature_two_tower requires genre, year, and user history tensors.")
        model = FeatureEnrichedRetrievalModel(
            num_users=num_users,
            num_movies=num_movies,
            movie_genre_features=movie_genre_features,
            movie_year_features=movie_year_features,
            user_history_padded=user_history_padded,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )
    else:
        model = RetrievalModel(
            num_users=num_users,
            num_movies=num_movies,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            use_layer_norm=config.get("use_layer_norm", False),
        )
    return model.to(device)
