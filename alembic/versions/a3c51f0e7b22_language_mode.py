"""FR-22 language mode on the user profile

Revision ID: a3c51f0e7b22
Revises: f808e2a33027
Create Date: 2026-11-18 00:30:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = 'a3c51f0e7b22'
down_revision: Union[str, Sequence[str], None] = 'f808e2a33027'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('user_profiles', sa.Column('language_mode', sa.String(length=10), server_default='awam', nullable=False))


def downgrade() -> None:
    op.drop_column('user_profiles', 'language_mode')
